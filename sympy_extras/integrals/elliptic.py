"""Definite integrals with the square root of a cubic or a quartic,
reduced to Legendre's elliptic integrals.

An integral `\\int R(x)\\, P(x)^{\\pm 1/2}\\, dx` with `R` rational and `P` a
polynomial of degree three or four with real roots is elliptic. The
classical reduction [Byrd]_, [DLMF]_ (chapter 19.29) maps the range
onto the standard one through a linear or a bilinear substitution
`x = X(s)`, `s = \\sin^2\\theta`, chosen so that the roots of `P` go to
`0`, `1`, `1/m` and (for a quartic) to the pole of `X`: on the cell of
the real line between consecutive roots, or beyond the extreme roots,
the radicand becomes `C\\, s(1 - s)(1 - m s)` up to a square, and the
integrand

.. math::

    R(X(s))\\, X'(s)\\, P(X(s))^{\\pm 1/2}\\, ds = \\frac{Q(s)\\, ds}{\\sqrt{s(1 - s)(1 - m s)}}
    = \\frac{2\\, Q(\\sin^2\\theta)\\, d\\theta}{\\sqrt{1 - m \\sin^2\\theta}}

with `Q` rational. The partial fractions of `Q` give the three kinds
(SymPy's parameter convention, `m = k^2`):

* `\\int_0^{\\pi/2} \\sin^{2j}\\theta\\, d\\theta / \\sqrt{1 - m\\sin^2\\theta} = J_j(m)` with
  `J_0 = K(m)`, `J_1 = (K - E)/m` and the recurrence
  `(2j + 1) m J_{j+1} = 2j(1 + m) J_j - (2j - 1) J_{j-1}` (Byrd–Friedman 310);
* `\\int_0^{\\pi/2} d\\theta / ((1 - n\\sin^2\\theta)\\sqrt{1 - m\\sin^2\\theta}) = \\Pi(n \\mid m)`;
* the incomplete integrals `F(\\phi \\mid m)`, `E(\\phi \\mid m)`,
  `\\Pi(n; \\phi \\mid m)` when an endpoint is not a root of `P`, with
  `\\phi = \\arcsin\\sqrt{s}` at the image of the endpoint.

An even radicand with an even `R` is first reduced by `y = x^2` (the
lemniscate integral `\\int_0^1 dx/\\sqrt{1 - x^4}` becomes a cubic case);
a quartic beyond its extreme root by `u = 1/(x - r)`, which makes it a
cubic. Trigonometric integrands `Q(\\sin^2\\theta)(1 - m\\sin^2\\theta)^{\\pm 1/2}`
over `(0, \\phi)` are read directly. The order of symbolic roots is
decided by :func:`sympy_extras.assumptions.ask.ask` under the assumptions.

When two roots of `P` are complex, `P = \\lambda (a - x)(x - b)((x - p)^2 + q^2)`
on the cell `(b, a)` (or `P = \\lambda (x - a)((x - p)^2 + q^2)` beyond the
single real root of a cubic), the reduction of Byrd–Friedman 241 and
240 maps the cell onto `t = \\cos\\theta \\in (-1, 1)` through the bilinear
substitution

.. math::

    x = \\frac{aB + bA - t\\,(aB - bA)}{A + B + t\\,(A - B)}, \\qquad
    A^2 = (a - p)^2 + q^2, \\quad B^2 = (b - p)^2 + q^2,

(`x = a + A(1 - t)/(1 + t)` for the cubic), for which
`P(x)\\, dt^2 = \\lambda AB\\, X'(t)^2 (1 - t^2)(1 - m + m t^2)\\, dt^2` with
`m = ((a - b)^2 - (A - B)^2)/(4AB)` (`m = (A - a + p)/(2A)` for the
cubic): `dx/\\sqrt{P} = d\\theta/\\sqrt{\\lambda AB (1 - m\\sin^2\\theta)}`. The
rational prefactor `G(t)` left by `R` is split into its even and odd
parts in `t`: the even part is a rational function of
`s = \\sin^2\\theta = 1 - t^2` and gives the Legendre form above, the odd
part is `t\\, G_o(t^2)` and its integral in `s` is elementary (it
vanishes over the whole cell). A quartic with a complex pair beyond
its extreme real root is inverted first, `u = 1/(x - r)`. The split
mirrors a pole of `R` at `t_p` to `-t_p`: both parts have the pole
`s_p = 1 - t_p^2`, on both sides of `t = 0`. On a range which holds the
mirror image `-t_p` and not the pole, the integrals of the two parts
diverge and their sum does not: the value is the sum of their finite
parts, in which the boundary terms `\\sqrt{W}/D^{k-1}` of the reduction
of a multiple pole are the same functions on both sides of `s_p` and
the simple pole left is Cauchy's principal value, for the third kind
([DLMF]_ 19.7.8 with the principal value of `R_C`, 19.2.20, for
`n \\sin^2\\phi > 1`, `n > 1 > m > 0`)

.. math::

    \\Pi(n; \\phi \\mid m) = F(\\phi \\mid m) - \\Pi(m/n; \\phi \\mid m)
    + \\sqrt{\\frac{n}{(n - 1)(n - m)}}\\,
    \\log\\frac{\\sqrt{n (1 - u)(1 - m u)} + \\sqrt{(n - 1)(n - m) u}}{\\sqrt{(n u - 1)(n - m u)}},
    \\qquad u = \\sin^2\\phi,

(`\\Pi(n \\mid m) = K(m) - \\Pi(m/n \\mid m)` for the complete integral) and
for the elementary odd part the logarithm of the absolute value. The
singular terms cancel in the sum, an antiderivative of a function which
is regular at `-t_p`, and the rest is the same function on both sides.
The same real forms are used at two points beyond a pole which lies
below the range.

For `dx/\\sqrt{P}` alone the cosine map gives the one form
`g\\,(F(\\arccos t_0 \\mid m) - F(\\arccos t_1 \\mid m))` with the amplitudes in
`(0, \\pi)` (Byrd–Friedman 240.00, 241.00), which needs no sign of the
images `t_0`, `t_1` of the ends: it is used when the assumptions do not
settle them (an end or the real root in a parameter). With a rational
prefactor the same holds part by part: in `\\theta = \\arccos t \\in (0,
\\pi)` the antiderivative of the even part is Legendre's integrals at
the amplitude `\\theta` itself, which continue beyond `\\pi/2`, with the
boundary terms `\\sin^{2k-1}\\theta \\cos\\theta \\sqrt{1 - m \\sin^2\\theta}`
carrying the sign of `\\cos\\theta = t`, and the odd part is a function
of `s` as it is; this needs no pole of the parts in `0 < s \\le 1`.

A range on which the radicand is negative, or changes its sign, is cut
at the real roots inside it; on each piece every square root of a
negative factor is the principal one, `(-u)^{n/2} = i^n u^{n/2}` for
`u > 0`, and the piece is `i^n` times an integral with a positive
radicand. A function of `\\cos x` alone over a range within `[0, \\pi]`
is the algebraic integral in `u = \\cos x`, `dx = -du/\\sqrt{1 - u^2}`
(:func:`cosine_substitution`), whose radicand need not be positive.

When no root is real, `P = \\lambda\\, ((x - p_1)^2 + q_1^2)((x - p_2)^2 + q_2^2)`
is positive on the whole line, and the reduction of Byrd–Friedman 267
maps the line onto `\\theta \\in (-\\pi/2, \\pi/2)`: the bilinear
substitution `x = (\\beta + \\alpha t)/(1 + t)`, with `\\alpha > \\beta` the
roots of `z^2 - u z + v` for `(\\beta - p_i)(\\alpha - p_i) = -q_i^2` (the
shift `x = p + t` when the quadratics share their centre), sends both
quadratics to `(A_i t^2 + B_i)/(1 + t)^2`, and `t = \\lambda\\tan\\theta`
with `\\lambda^2 = B_1/A_1` gives `P\\, dt^2 = \\lambda B_1 B_2 (1 - m\\sin^2\\theta)
X'(t)^2 dt^2/\\cos^4\\theta` with `m = 1 - A_2 B_1/(A_1 B_2)` (the labels
chosen so that `0 < m < 1`). In `s = \\sin^2\\theta` the even part of the
rational prefactor in `t` is a Legendre form and the odd part a rational
function times `1/\\sqrt{1 - m s}`, elementary; the range is cut at the
pole `x = \\alpha` of the map (`\\theta = \\pm\\pi/2`) and at `t = 0`. A
numeric radicand whose quadratic factors are irrational (`x^4 + x - 1`,
`x^4 + x + 1`) is factored through its roots: the real ones and the real
parts and moduli of the complex ones are real algebraic numbers
(:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`, SymPy's
``CRootOf`` through :mod:`sympy_extras.interop`) of their own minimal
polynomials (from resultants), carried through the reduction as dummies
whose sign questions are decided numerically at sixty digits, and
restored at the end; the values are exact but large.

The organising principle behind the tables is Carlson's symmetric
integral `R_F(x, y, z) = \\frac12\\int_0^\\infty dt/\\sqrt{(t + x)(t + y)(t + z)}`
[Carlson]_, [DLMF]_ (19.25): the complete integral of `dx/\\sqrt{P}`
over a cell of the real roots is `2 R_F` of the three differences of
the other roots from the cell (DLMF 19.29.4–19.29.7), whatever their
reality, and Legendre's functions are its special values
`K(m) = R_F(0, 1 - m, 1)`, `F(\\phi \\mid m) = \\sin\\phi\\, R_F(\\cos^2\\phi, 1 - m\\sin^2\\phi, 1)`
(DLMF 19.25.1, 19.25.5). The substitutions above are the changes of
variable that bring the Carlson arguments to Legendre's; the results
are written with the core's ``elliptic_k``, ``elliptic_e``, ``elliptic_f``
and ``elliptic_pi`` (:mod:`sympy_extras.functions.special.elliptic_integrals`).

The constants of a reduction (the modulus, the images of the poles, the
radical `A` of the cosine map) are elements of a typed field, chosen by
:func:`~sympy_extras.integrals._ellipticfractions.constant_field`: the
rational numbers, a number field (that of the real root of an
irreducible numeric cubic, which travels as a dummy), the rational
functions of the parameters, with `A` adjoined as `K[A]/(A^2 - N)`. The
partial fractions, the reductions of the multiple poles and the even
and odd parts are computed there
(:mod:`sympy_extras.integrals._ellipticfractions`), not by the
cancellation of expressions. With one real parameter in an interval
with rational ends, the inequalities which place the poles and the ends
are decided by the real roots of polynomials in the parameter
(:func:`~sympy_extras.integrals._ellipticfractions.sign_on_interval`);
a value which holds off isolated points of the interval (a pole sent to
infinity by the map) comes with the condition which leaves them out.

The module is native: it works on the expressions of the core with the
native polynomials (factorisations over ``ZZ`` and the polynomial rings
of the parameters; the partial fractions from the Laurent coefficients
at the linear factors over the field of the constants; the real roots
as indexed roots), the native ``ask`` and
the numerical values of :mod:`sympy_extras._numeric`, and imports no
SymPy. The rational antiderivative of the elementary odd part of the
two-pairs case is the native ``ratint`` of
:mod:`sympy_extras.integrals.risch.rationaltools`.
:mod:`sympy_extras.integrals.elliptic_sympy` is the SymPy face.

Examples
========

>>> from sympy_extras.core import symbols, Symbol, sqrt, oo, pi, Rational
>>> from sympy_extras.functions import sin
>>> from sympy_extras.integrals.elliptic import elliptic_integral
>>> x, theta = symbols('x theta')
>>> k = Symbol('k', positive=True)
>>> elliptic_integral(1/sqrt(x*(1 - x)*(1 - k**2*x)), x, 0, 1, k < 1)
ConditionalValue(2*elliptic_k(k**2))
>>> elliptic_integral(1/sqrt(x*(x - 1)*(2 - x)*(3 - x)), x, 1, 2)
ConditionalValue(elliptic_k(3/4))
>>> elliptic_integral(sqrt(1 - k**2*sin(theta)**2), theta, 0, pi/2, k < 1)
ConditionalValue(elliptic_e(k**2))

References
==========

.. [Byrd] P. F. Byrd, M. D. Friedman, *Handbook of Elliptic Integrals
   for Engineers and Scientists*, 2nd ed., Springer, 1971, chapter 2
   (the substitutions), the tables 230–260 (240 and 241 for the complex
   roots, 267 for two complex pairs) and 310–340.
.. [Carlson] B. C. Carlson, *Numerical computation of real or complex
   elliptic integrals*, Numerical Algorithms 10 (1995), 13–26;
   *A table of elliptic integrals of the third kind*, Mathematics of
   Computation 51 (1988), 267–280.
.. [DLMF] NIST Digital Library of Mathematical Functions, chapter 19,
   sections 19.2 (Legendre's integrals), 19.25 (Legendre's integrals
   as symmetric integrals) and 19.29 (reduction of
   `\\int R(x, \\sqrt{P})\\, dx`), https://dlmf.nist.gov/19.
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series,
   and Products*, 7th ed., sections 3.13–3.16.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Final, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras._numeric import reliable_value
from sympy_extras._special_values import _undefined_parts
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand, expand_power_base
from sympy_extras.core.logic import And, Boolean, and_, false, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, I, Infinity, Integer, NegativeInfinity, Rational, oo, pi
from sympy_extras.core.power import Pow, pow, sqrt
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne
from sympy_extras.core.singleton import S
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import Abs, Im, Re, abs_, im
from sympy_extras.functions.elementary.exponential import log
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, acos, asin, cos, sin
from sympy_extras.functions.special.elliptic_integrals import (EllipticE, EllipticF, EllipticK, EllipticPi, elliptic_e,
                                                               elliptic_f, elliptic_k, elliptic_pi)
from sympy_extras.polys.cad.indexedroot import IndexedRoot, indexed_root
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel, factor, resultant, sqf_list
from sympy_extras.polys.rootisolation import dup_count_real_roots
from sympy_extras.sets.sets import Reals
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import radsimp
from ._ellipticfractions import (VARIES, Fractions, _coefficients, _expr, _factor_list, _fresh, _Placeholders,
                                 constant_field, constant_signature, sign_on_interval, zeros_on_interval)
from .conditions import ConditionalValue, plain_symbols, with_symbol_facts

__all__ = ['elliptic_integral', 'radicand', 'real_roots', 'legendre_reduction', 'Reduction', 'cosine_substitution',
           'sine_substitution', 'quadratic_cube_root']

_TRIGONOMETRIC = (Sin, Cos, Tan, Cot, Sec, Csc)


def _budget() -> Optional[float]:
    return None if settings.timeout is None else settings.timeout / 4


def _ask(query: Boolean, assumptions: Assumptions) -> Optional[bool]:
    """``ask`` with the flags of the symbols (``positive=True``) turned
    into statements on plain symbols, which the CAD can use, within a
    budget (``None`` when the time is up). The algebraic numbers of a
    numeric radicand (indexed roots, the real parts and moduli of the
    complex roots, the radicals of the maps) travel as dummies whose
    values are the equalities ``Eq(dummy, value)`` among the assumptions:
    a query on them alone is decided numerically, at sixty digits with a
    margin (``None`` within it), and the equalities are dropped for the
    CAD. A query on one parameter restricted to an interval with rational
    ends, and on the radicals ``A`` with a fact ``Eq(A**2, N)``, is
    decided by the real roots of polynomials in the parameter
    (:func:`_decide_on_interval`), which costs nothing next to the CAD
    in the parameter and the radicals."""
    if query is true:
        return True
    if query is false:
        return False
    if not _EXCEPTIONAL:
        return _asked(query, assumptions)
    # the answers of a call of elliptic_integral, which asks the place of
    # a pole against a range for both ends, and again for every power of
    # a multiple pole (a hundred questions, a dozen different ones)
    if assumptions is None:
        under: tuple[Boolean, ...] = ()
    elif isinstance(assumptions, (Basic, bool)):
        under = (to_boolean(assumptions),)
    else:
        under = tuple(to_boolean(item) for item in assumptions)
    answers = _EXCEPTIONAL[-1].answers
    key = (query, under)
    if key not in answers:
        answers[key] = _asked(query, assumptions)
    return answers[key]


def _asked(query: Boolean, assumptions: Assumptions) -> Optional[bool]:
    """:func:`_ask`, computed."""
    values, rest = _numeric_values(assumptions)
    symbols = query.free_symbols
    if values and symbols and symbols <= set(values):
        return _decide_numerically(query, values)
    decided = _decide_on_interval(query, rest)
    if decided is not None:
        return decided.answer
    plain = plain_symbols(symbols)
    if not plain:
        return attempt(lambda: ask(query, rest), _budget(), native=True)
    rule: dict[Basic, Basic] = {s: p for s, p in plain.items()}
    on_plain = to_boolean(query._xreplace_evaluated(rule))
    return attempt(lambda: ask(on_plain, with_symbol_facts(rest, symbols, plain)), _budget(), native=True)


class SettledValue(ConditionalValue):
    """A value of :func:`elliptic_integral` whose condition leaves out
    every isolated value of the parameter at which it is not defined:
    they need not be looked for again."""

    __slots__ = ()


class _Exceptional:
    """The points of the parameter which the decisions of a call of
    :func:`elliptic_integral` left out: the value holds off them. And
    the ``answers`` of :func:`_ask` in that call, by the question and
    the assumptions; and whether the points at which the value is not
    defined are all among them (``settled``)."""

    __slots__ = ('conditions', 'answers', 'settled')

    def __init__(self) -> None:
        self.settled: bool = True
        self.conditions: Final[dict[Boolean, None]] = {}
        self.answers: Final[dict[tuple[Boolean, tuple[Boolean, ...]], Optional[bool]]] = {}


#: the collectors of the calls of :func:`elliptic_integral` under way
_EXCEPTIONAL: Final[list[_Exceptional]] = []


def _flat(statements: Sequence[Boolean]) -> list[Boolean]:
    """The statements with the conjunctions among them opened."""
    result: list[Boolean] = []
    for statement in statements:
        if isinstance(statement, And):
            result.extend(_flat([to_boolean(a) for a in statement.args]))
        else:
            result.append(statement)
    return result


class _Decided:
    """An answer of :func:`_decide_on_interval`: ``True``, ``False``, or
    ``None`` for a statement which holds on a part of the interval only."""

    __slots__ = ('answer',)

    def __init__(self, answer: Optional[bool]) -> None:
        self.answer: Final[Optional[bool]] = answer


def _interval_of(difference: Expr, assumptions: Assumptions) -> Optional[
        tuple[Symbol, Optional[Fraction], Optional[Fraction], list[tuple[Symbol, Expr]]]]:
    """The one real parameter of ``difference``, the open interval with
    rational ends (``None`` for an infinite one) which is all that the
    assumptions say of it, and the radicals ``(A, N)`` of their facts
    ``Eq(A**2, N)`` in ``difference``; ``None`` when the expression or
    the assumptions are not of this kind."""
    if assumptions is None or isinstance(assumptions, (Basic, bool)):
        statements: list[Boolean] = [] if assumptions is None else [to_boolean(assumptions)]
    else:
        statements = [to_boolean(item) for item in assumptions]
    statements = _flat(statements)
    squares: list[tuple[Symbol, Expr]] = []
    others: list[Boolean] = []
    for statement in statements:
        if isinstance(statement, Eq) and isinstance(statement.lhs, Pow) and statement.lhs.exp == 2 \
                and isinstance(statement.lhs.base, Dummy):
            squares.append((statement.lhs.base, statement.rhs))
        else:
            others.append(statement)
    radicals = {symbol for symbol, _ in squares}
    needed: set[Basic] = set(difference.free_symbols)
    for symbol, square in reversed(squares):
        if symbol in needed:
            needed |= square.free_symbols
    parameters = [symbol for symbol in needed if symbol not in radicals]
    if len(parameters) != 1:
        return None
    parameter = parameters[0]
    if not isinstance(parameter, Symbol):
        return None
    used = [(symbol, square) for symbol, square in squares if symbol in needed]
    lower: Optional[Fraction] = None
    upper: Optional[Fraction] = None
    if parameter.is_positive:
        lower = Fraction(0)
    elif parameter.is_negative:
        upper = Fraction(0)
    elif parameter.is_nonnegative or parameter.is_nonpositive or parameter.is_nonzero:
        return None
    later: list[Boolean] = []
    real = parameter.is_extended_real is True
    for statement in others:
        if statement == element(parameter, Reals):
            real = True
            continue
        if parameter not in statement.free_symbols:
            continue
        bound: Optional[Rational] = None
        above = False
        if isinstance(statement, (Gt, Lt)):
            if statement.lhs == parameter and isinstance(statement.rhs, Rational):
                bound, above = statement.rhs, isinstance(statement, Gt)
            elif statement.rhs == parameter and isinstance(statement.lhs, Rational):
                bound, above = statement.lhs, isinstance(statement, Lt)
        if bound is None:
            later.append(statement)
            continue
        value = Fraction(bound.p, bound.q)
        if above:
            lower = value if lower is None else max(lower, value)
        else:
            upper = value if upper is None else min(upper, value)
    if lower is None and upper is None and not real:
        # (nothing says that the parameter is real)
        return None
    # the other statements must follow from the interval (the facts on
    # the radicals do): the interval is then all that is assumed
    for statement in later:
        if not isinstance(statement, (Gt, Ge, Lt, Le)) or not statement.free_symbols <= needed:
            return None
        implied = sign_on_interval(statement.lhs - statement.rhs, parameter, lower, upper, used)
        if implied != (1 if isinstance(statement, (Gt, Ge)) else -1):
            return None
    return parameter, lower, upper, used


def _decide_on_interval(query: Boolean, assumptions: Assumptions) -> Optional[_Decided]:
    """The inequality ``query`` between rational functions of one real
    parameter and of radicals ``A`` (dummies with ``Eq(A**2, N)`` among
    the assumptions, ``A`` the positive root) under assumptions which
    put the parameter in an open interval with rational ends: decided by
    :func:`~sympy_extras.integrals._ellipticfractions.sign_on_interval`.
    ``None`` when the query or the assumptions are not of this kind or
    that function does not tell: the caller asks the general procedure.
    A sign which holds on the interval but for isolated points, where
    the function is not defined or vanishes, is an answer when a call of
    :func:`elliptic_integral` collects these points for its condition.
    (The bug: with the parameter, the positions of the poles of
    ``sqrt(t**3 - a)/(t + 2)**3`` against the range took the cylindrical
    decomposition in the parameter and the radical minutes each.)"""
    if not isinstance(query, (Gt, Ge, Lt, Le)):
        return None
    difference = query.lhs - query.rhs
    interval = _interval_of(difference, assumptions)
    if interval is None:
        return None
    parameter, lower, upper, used = interval
    points: list[Expr] = []
    sign = sign_on_interval(difference, parameter, lower, upper, used, points if _EXCEPTIONAL else None)
    if sign is None:
        return None
    if sign == VARIES:
        return _Decided(None)
    for point in points:
        _EXCEPTIONAL[-1].conditions[Ne(parameter, point)] = None
    if isinstance(query, Gt):
        return _Decided(sign == 1)
    if isinstance(query, Ge):
        return _Decided(sign >= 0)
    if isinstance(query, Lt):
        return _Decided(sign == -1)
    return _Decided(sign <= 0)


def _numeric_values(assumptions: Assumptions) -> tuple[dict[Symbol, Expr], Assumptions]:
    """The values ``Eq(dummy, value)`` among the assumptions, and the
    other assumptions."""
    if assumptions is None or isinstance(assumptions, (Basic, bool)):
        return ({}, assumptions)
    values: dict[Symbol, Expr] = {}
    rest: list[Boolean] = []
    for item in assumptions:
        item_ = to_boolean(item)
        if isinstance(item_, Eq) and isinstance(item_.lhs, Dummy):
            values[item_.lhs] = item_.rhs
        else:
            rest.append(item_)
    return (values, rest)


def _numeric(e: Expr, values: dict[Symbol, Expr], evaluated: bool = True) -> Expr:
    """``e`` with the dummies replaced by their values (which may refer
    to other dummies) until none is left; the rebuilt nodes evaluated, or
    not (a value in indexed roots, see :func:`_restore`)."""
    rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
    result = e
    for _ in range(8):
        if not result.atoms(Dummy) & set(values):
            break
        replaced = result._xreplace_evaluated(rule) if evaluated else result.xreplace(rule)
        result = _expr(replaced)
    return result


def _decide_numerically(query: Boolean, values: dict[Symbol, Expr]) -> Optional[bool]:
    if isinstance(query, Eq):
        difference = _numeric(query.lhs - query.rhs, values)
        return True if difference == 0 else None
    if not isinstance(query, (Gt, Ge, Lt, Le)):
        return None
    difference = _numeric(query.lhs - query.rhs, values)
    if difference.free_symbols:
        return None
    approximation = reliable_value(difference, 60)
    if not isinstance(approximation, Float):
        return None
    if abs(approximation) < Float(10)**(-40):
        return None
    positive = bool(approximation > 0)
    if isinstance(query, (Gt, Ge)):
        return positive
    return not positive


def _with_facts(assumptions: Assumptions, facts: Sequence[Boolean]) -> Assumptions:
    """The assumptions together with more facts."""
    if not facts:
        return assumptions
    combined: list[Boolean] = list(facts)
    if isinstance(assumptions, (Basic, bool)):
        combined.append(to_boolean(assumptions))
    elif assumptions is not None:
        combined.extend(to_boolean(a) for a in assumptions)
    return combined


_HALF: Final[Expr] = S.Half
#: how many times the substitutions may be chained (an even radicand,
#: then a quartic beyond its extreme root, then the cubic case)
_MAX_DEPTH = 4


def _degree(e: Expr, s: Symbol) -> Optional[int]:
    """The degree of the polynomial ``e`` in ``s`` (``-1`` for zero),
    ``None`` when it is not a polynomial."""
    coefficients = _coefficients(e, s)
    if coefficients is None:
        return None
    return max(coefficients, default=-1)


def _rational_coefficients(e: Expr, s: Symbol) -> Optional[list[Fraction]]:
    """The dense coefficients (highest degree first) of a polynomial in
    ``s`` with rational coefficients, ``None`` otherwise."""
    coefficients = _coefficients(e, s)
    if not coefficients:
        return None
    dense: list[Fraction] = []
    for degree in range(max(coefficients), -1, -1):
        c = coefficients.get(degree, Integer(0))
        if not isinstance(c, Rational):
            return None
        dense.append(Fraction(c.p, c.q))
    return dense


def _low_degree_roots(e: Expr, s: Symbol) -> Optional[list[Expr]]:
    """The roots of a polynomial of degree one or two in ``s`` (SymPy's
    ``solve`` of the old module), the constants held by placeholders."""
    hidden = _Placeholders(s)
    try:
        found = roots(Poly(hidden.hide(expand(e)), s), multiple=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if not isinstance(found, list):
        return None
    result: list[Expr] = []
    for r in found:
        restored = hidden.restore(r)
        if restored not in result:
            result.append(restored)
    return result


def _real_roots_rational(e: Expr, s: Symbol) -> Optional[list[Expr]]:
    """The distinct real roots of a polynomial with rational coefficients,
    increasing, as rational numbers, radicals or indexed roots (SymPy's
    ``real_roots`` in ``CRootOf``)."""
    dense = _rational_coefficients(e, s)
    if dense is None:
        return None
    count = dup_count_real_roots(dense)
    return [indexed_root(e, s, i) for i in range(count)]


class Reduction:
    """The Legendre form of an elliptic integral,
    ``Integral(Q(s)/sqrt(s*(1 - s)*(1 - m*s)), (s, lower, upper))``.

    Attributes
    ==========

    Q : Expr
        A rational function of ``s``.
    m : Expr
        The parameter (``k**2``).
    s : Symbol
    lower, upper : Expr
        The range of ``s`` inside ``[0, 1]``.
    """

    __slots__ = ('Q', 'm', 's', 'lower', 'upper')

    def __init__(self, Q: ExprLike, m: ExprLike, s: Symbol, lower: ExprLike, upper: ExprLike) -> None:
        self.Q: Final[Expr] = to_expr(Q)
        self.m: Final[Expr] = to_expr(m)
        self.s: Final[Symbol] = s
        self.lower: Final[Expr] = to_expr(lower)
        self.upper: Final[Expr] = to_expr(upper)

    def __repr__(self) -> str:
        return "Reduction(%s, m=%s, (%s, %s, %s))" % (self.Q, self.m, self.s, self.lower, self.upper)



# ---------------------------------------------------------------------------
# Reading the integrand

def radicand(f: ExprLike, x: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """``(R, P, e)`` with ``f == R * P**e``, ``e`` equal to ``1/2`` or
    ``-1/2``, ``P`` a polynomial in ``x`` of degree three or four and
    ``R`` a rational function of ``x``; the square roots of several
    factors are combined into one, and a half-integer power ``x**(3/2)``
    is ``x`` times ``sqrt(x)``. ``None`` when ``f`` is not of this form.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.integrals.elliptic import radicand
    >>> x = symbols('x')
    >>> radicand(x/sqrt((1 - x**2)*(4 - x**2)), x)
    (x, (1 - x**2)*(4 - x**2), -1/2)
    >>> radicand(sqrt(x)*sqrt(1 - x)/sqrt(4 - x), x)
    (-1/(x - 4), x*(1 - x)*(4 - x), 1/2)
    """
    halves: list[tuple[Expr, Expr]] = []
    rest: Expr = Integer(1)
    for factor_ in Mul.make_args(to_expr(f)):
        if isinstance(factor_, Pow) and factor_.has(x) and isinstance(factor_.exp, Rational) \
                and factor_.exp.q == 2:
            base = factor_.base
            if not base.is_polynomial(x):
                return None
            halves.append((base, factor_.exp))
        else:
            rest = rest * factor_
    if not halves:
        return None
    # the sign of the root: that of the factor of highest degree with a
    # bare square root, the denominator by default
    exponent: Expr = -_HALF
    best = -1
    for base, q in halves:
        degree = _degree(base, x)
        if degree is None:
            return None
        if abs(q) == _HALF and degree > best:
            best, exponent = degree, q
    P: Expr = Integer(1)
    for base, q in halves:
        P = P * base
        rest = rest * base**(q - exponent)
    degree = _degree(P, x)
    if degree is None:
        return None
    rest = cancel(rest)
    if degree not in (3, 4) or not rest.is_rational_function(x):
        return None
    return (rest, P, exponent)


def real_roots(P: ExprLike, x: Symbol, assumptions: Assumptions = None) -> Optional[list[Expr]]:
    """The roots of ``P`` sorted increasingly, when they are all real and
    distinct: numeric roots as indexed roots
    (:class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`, SymPy's
    ``CRootOf``) or radicals, symbolic ones from the linear and quadratic
    factors of ``P``, ordered by :func:`~sympy_extras.assumptions.ask.ask`
    under the assumptions. ``None`` otherwise.

    >>> from sympy_extras.core import symbols, Symbol
    >>> from sympy_extras.integrals.elliptic import real_roots
    >>> x = symbols('x')
    >>> k = Symbol('k', positive=True)
    >>> real_roots((1 - x**2)*(1 - k**2*x**2), x, k < 1)
    [-1/k, -1, 1, 1/k]
    """
    P_ = to_expr(P)
    degree = _degree(P_, x)
    if degree is None or degree < 1:
        return None
    found: list[Expr] = []
    if not P_.free_symbols - {x}:
        # a numeric polynomial: the roots with SymPy's all_roots, which
        # does not sort the roots over EX (irrational coefficients)
        dense = _rational_coefficients(P_, x)
        if dense is None:
            return None
        reals = _real_roots_rational(P_, x)
        if reals is None or len(reals) != degree:
            # complex or repeated roots
            return None
        found = reals
    else:
        factored = _factor_list(P_, x)
        if factored is None:
            return None
        _, factors = factored
        for factor_, multiplicity in factors:
            if multiplicity != 1 or not factor_.has(x):
                if factor_.has(x):
                    return None
                continue
            factor_degree = _degree(factor_, x)
            if factor_degree is None or factor_degree > 2:
                return None
            solutions = _low_degree_roots(factor_, x)
            if solutions is None:
                return None
            for r in solutions:
                if r.is_extended_real is False:
                    return None
                # p + I q with real symbols: real only where q vanishes
                imaginary = im(r)
                if imaginary != 0 and not imaginary.has(Im, Re) \
                        and _ask(Eq(imaginary, 0), assumptions) is not True:
                    return None
                found.append(r)
    if len(found) != degree:
        return None
    ordered: list[Expr] = []
    for r in found:
        position = 0
        for q in ordered:
            verdict = _less(q, r, assumptions)
            if verdict is None:
                return None
            if verdict:
                position += 1
        ordered.insert(position, r)
    return ordered


def _less(a: Expr, b: Expr, assumptions: Assumptions) -> Optional[bool]:
    """``a < b`` for two real numbers, ``None`` if undecided or equal."""
    if a == b:
        return None
    if isinstance(a, IndexedRoot) or isinstance(b, IndexedRoot):
        difference = numeric_value(b - a, 100)
        if difference is None or difference.imag != 0 or difference.real == 0:
            return None
        return bool(difference.real > 0)
    # the sign of a quotient is the sign of the product of its parts, a
    # polynomial question the assumptions can decide (1 < 1/k**2 under k < 1)
    numerator, denominator = cancel(b - a).as_numer_denom()
    try:
        query = numerator * denominator > 0
    except TypeError:
        # a comparison of numbers that are not real
        return None
    return _ask(query, assumptions)


def _position(point: Expr, roots_: Sequence[Expr], assumptions: Assumptions) -> Optional[int]:
    """The cell of ``point`` among the roots: ``2 i`` when it is the
    ``i``-th root, ``2 i + 1`` when it lies strictly between the ``i``-th
    and the next (``-oo`` is ``-1``, ``oo`` is ``2 n + 1``)."""
    if isinstance(point, NegativeInfinity):
        return -1
    if isinstance(point, Infinity):
        return 2 * len(roots_) - 1
    for i, r in enumerate(roots_):
        if point == r or (_ask(point - r >= 0, assumptions) is True
                          and _ask(point - r <= 0, assumptions) is True):
            return 2 * i
        below = _less(point, r, assumptions)
        if below is None:
            return None
        if below:
            return 2 * i - 1
    return 2 * len(roots_) - 1


# ---------------------------------------------------------------------------
# The substitutions

class _Substitution:
    """``x = X(s)`` on a cell, with the parameter ``m``."""

    __slots__ = ('X', 'm', 's')

    def __init__(self, X: Expr, m: Expr, s: Symbol) -> None:
        self.X: Final[Expr] = X
        self.m: Final[Expr] = m
        self.s: Final[Symbol] = s


def _cell_substitution(roots_: Sequence[Expr], cell: int, s: Symbol,
                       assumptions: Assumptions) -> Optional[_Substitution]:
    """The substitution of the cell (an odd index of :func:`_position`)."""
    n = len(roots_)
    if cell < -1 or cell > 2 * n - 1 or cell % 2 == 0:
        return None
    if cell == -1 or cell == 2 * n - 1:
        if n != 3:
            return None
        r1, r2, r3 = roots_
        if cell == 2 * n - 1:
            # (r_3, oo): x = r_3 + (r_3 - r_2) s/(1 - s), m = (r_2 - r_1)/(r_3 - r_1)
            return _Substitution(r3 + (r3 - r2) * s / (1 - s), (r2 - r1) / (r3 - r1), s)
        # (-oo, r_1): x = r_1 - (r_2 - r_1) s/(1 - s), m = (r_3 - r_2)/(r_3 - r_1)
        return _Substitution(r1 - (r2 - r1) * s / (1 - s), (r3 - r2) / (r3 - r1), s)
    i = (cell - 1) // 2
    lo, hi = roots_[i], roots_[i + 1]
    others = [r for j, r in enumerate(roots_) if j not in (i, i + 1)]
    if n == 3:
        r = others[0]
        if _less(hi, r, assumptions):
            return _Substitution(lo + (hi - lo) * s, (hi - lo) / (r - lo), s)
        return _Substitution(hi - (hi - lo) * s, (hi - lo) / (hi - r), s)
    # a quartic: a bilinear map with its pole at one of the other roots,
    # oriented so that the parameter lies in (0, 1)
    for pole, other in ((others[0], others[1]), (others[1], others[0])):
        for start, end in ((lo, hi), (hi, lo)):
            gamma = (pole - end) / (end - start)
            X = (pole * s + start * gamma) / (s + gamma)
            image = _preimage(X, s, other)
            if image is None or image == 0:
                continue
            m = cancel(1 / image)
            if _ask(m > 0, assumptions) and _ask(m < 1, assumptions):
                return _Substitution(X, m, s)
    return None


def _preimage(X: Expr, s: Symbol, point: Expr) -> Optional[Expr]:
    """The ``s`` with ``X(s) == point`` (``1`` for a point at infinity
    of a map with its pole at ``s = 1``): the root of the numerator of
    ``X(s) - point``, linear for the linear and bilinear maps (SymPy's
    ``solve`` of the old module)."""
    if isinstance(point, (Infinity, NegativeInfinity)):
        return Integer(1)
    numerator, denominator = cancel(X - point).as_numer_denom()
    coefficients = _coefficients(numerator, s)
    if coefficients is None or set(coefficients) - {0, 1} or 1 not in coefficients:
        return None
    solution = cancel(-coefficients.get(0, Integer(0)) / coefficients[1])
    if cancel(denominator.subs(s, solution)) == 0:
        return None
    return solution


def _reduce_on_cell(R: Expr, P: Expr, e: Expr, x: Symbol, roots_: Sequence[Expr], lo: Expr, hi: Expr,
                    cell: int, assumptions: Assumptions) -> Optional[Reduction]:
    """The Legendre form on a cell of the roots."""
    s = _fresh('s', positive=True)
    substitution = _cell_substitution(roots_, cell, s, assumptions)
    if substitution is None:
        return None
    X, m = substitution.X, substitution.m
    s_lo, s_hi = _preimage(X, s, lo), _preimage(X, s, hi)
    if s_lo is None or s_hi is None:
        return None
    sign: Expr = Integer(1)
    if _ask(s_lo < s_hi, assumptions) is False:
        s_lo, s_hi, sign = s_hi, s_lo, Integer(-1)
    for bound in (s_lo, s_hi):
        if _ask(bound >= 0, assumptions) is not True or _ask(bound <= 1, assumptions) is not True:
            return None
    split = _split_radicand(_expr(P.subs(x, X)), s, m, assumptions)
    if split is None:
        return None
    C, part = split
    # P(X(s))^e = C^e part^e sqrt(s(1-s)(1-ms))^(2e): with e = -1/2 the
    # integrand is R X' / (sqrt(C) part sqrt(s(1-s)(1-ms))), with e = 1/2
    # it is R X' sqrt(C) part s(1-s)(1-ms) / sqrt(s(1-s)(1-ms))
    Xp = X.diff(s)
    R_X = _expr(R.subs(x, X))
    if e == -_HALF:
        Q = R_X * Xp / (sqrt(C) * part)
    else:
        Q = R_X * Xp * sqrt(C) * part * s * (1 - s) * (1 - m * s)
    Q = cancel(sign * Q)
    if not Q.is_rational_function(s):
        return None
    return Reduction(Q, m, s, s_lo, s_hi)


def _split_radicand(P_s: Expr, s: Symbol, m: Expr,
                    assumptions: Assumptions) -> Optional[tuple[Expr, Expr]]:
    """``P(X(s))`` written as ``C * part**2 * s*(1 - s)*(1 - m*s)`` with
    ``C`` a positive constant and ``part`` a rational function of ``s``
    (positive on the range): the exponents of the three Legendre factors
    must be odd and those of every other factor even. ``(C, part)``, or
    ``None``."""
    numerator, denominator = cancel(P_s).as_numer_denom()
    C: Expr = Integer(1)
    exponents = {'s': 0, '1-s': 0, '1-ms': 0}
    forms: dict[str, Expr] = {'s': s, '1-s': 1 - s, '1-ms': 1 - m * s}
    others: list[tuple[Expr, int]] = []
    for polynomial, orientation in ((numerator, 1), (denominator, -1)):
        factored = _factor_list(polynomial, s)
        if factored is None:
            return None
        coefficient, factors = factored
        C = C * coefficient**orientation
        for factor_, multiplicity in factors:
            exponent = orientation * multiplicity
            if not factor_.has(s):
                C = C * factor_**exponent
                continue
            matched = False
            for name, form in forms.items():
                ratio = cancel(factor_ / form)
                if not ratio.has(s):
                    C = C * ratio**exponent
                    exponents[name] += exponent
                    matched = True
                    break
            if not matched:
                others.append((factor_, exponent))
    if any(v % 2 == 0 for v in exponents.values()):
        return None
    if any(exponent % 2 for _, exponent in others):
        return None
    if _ask(C > 0, assumptions) is not True:
        return None
    part: Expr = Integer(1)
    for name, form in forms.items():
        part = part * form**((exponents[name] - 1) // 2)
    for factor_, exponent in others:
        half = exponent // 2
        if half % 2:
            # an odd power of the square root of an even power: the
            # absolute value, decided on the range
            at_half = _expr(factor_.subs(s, S.Half))
            if _ask(at_half < 0, assumptions):
                factor_ = -factor_
            elif _ask(at_half > 0, assumptions) is not True:
                return None
        part = part * factor_**half
    return (C, part)


#: the elliptic functions of the reduction stand for dummies until the
#: value is complete (:func:`_reveal`): the core finds the facts of a
#: product or a sum with an elliptic function numerically (an incomplete
#: ``elliptic_pi`` is a quadrature at 160 bits), at every step of the
#: accumulation otherwise; one dummy for each value
_FUNCTION_DUMMIES: dict[tuple[str, tuple[Expr, ...]], Dummy] = {}
_FUNCTION_VALUES: dict[Basic, Basic] = {}
_ELLIPTIC = (EllipticK, EllipticE, EllipticF, EllipticPi)


def _cached(function: Callable[..., Expr], args: tuple[Expr, ...]) -> Expr:
    """``function(*args)``, a dummy standing for it when it is an elliptic
    function of numbers."""
    key = (function.__name__, args)
    found = _FUNCTION_DUMMIES.get(key)
    if found is not None:
        return found
    value = function(*args)
    if not isinstance(value, _ELLIPTIC) or value.free_symbols:
        return value
    symbol = _fresh(function.__name__)
    # the value first: a time limit firing between the two left a dummy
    # without a value, which :func:`_reveal` kept in every later answer
    # with the same function
    _FUNCTION_VALUES[symbol] = value
    _FUNCTION_DUMMIES[key] = symbol
    return symbol


def _reveal(e: Expr) -> Expr:
    """``e`` with the dummies of :func:`_cached` replaced by the elliptic
    functions they stand for."""
    rule: dict[Basic, Basic] = {d: _FUNCTION_VALUES[d] for d in e.atoms(Dummy) if d in _FUNCTION_VALUES}
    if not rule:
        return e
    return _expr(e._xreplace_evaluated(rule))


def _forget_functions() -> None:
    """Drop the dummies of :func:`_cached` (between two integrals, when
    there are many)."""
    if len(_FUNCTION_VALUES) > 4096:
        _FUNCTION_DUMMIES.clear()
        _FUNCTION_VALUES.clear()

# ---------------------------------------------------------------------------
# The reduction to K, E and Pi

class _Radical:
    """The antiderivatives of ``s**j/sqrt(W(s))`` and of
    ``1/((alpha s + beta) sqrt(W(s)))`` for one radicand ``W``, normalised
    at ``s = 0``: for Legendre's ``W = s (1 - s)(1 - m s)`` they are the
    elliptic integrals, for ``W = s (1 - m s)`` they are elementary."""

    __slots__ = ('m',)

    def __init__(self, m: Expr) -> None:
        self.m: Final[Expr] = m

    def W(self, s: Expr) -> Expr:
        raise NotImplementedError

    def root(self, s: Expr) -> Expr:
        """``sqrt(W(s))`` at a point of the range."""
        return sqrt(self.W(s))

    def power(self, j: int, upper: Expr) -> Expr:
        raise NotImplementedError

    def simple_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions) -> Optional[Expr]:
        raise NotImplementedError

    def principal_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                       field: Fractions) -> Optional[Expr]:
        """:meth:`simple_pole` at a point beyond the pole, which lies
        between ``0`` and ``upper``: Cauchy's principal value of the
        integral from ``0``, a real number."""
        return self.simple_pole(c, alpha, beta, upper, assumptions, field)

    def either_side(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions, at: bool = False) -> Optional[Expr]:
        """The one form of :meth:`simple_pole` before the pole ``0 < p <
        1`` and of :meth:`principal_pole` beyond it, for a point whose
        side of the pole is not known; ``None`` when there is none. With
        ``at`` the point is the pole, and the value is what is left of
        the form there without its term in ``log(Abs(s - p))``."""
        return None

    def boundary(self, upper: Expr, k: int, field: Fractions) -> Expr:
        """The coefficient of ``(s - u)**k`` in the expansion of
        ``sqrt(W(s))`` at the point ``u``: with ``W = w_0 + w_1 d + ...``
        that of the square root ``v`` is read off ``v**2 = W``, ``2 v_0
        v_k = w_k - sum(v_i v_(k - i))``."""
        s = _fresh('s')
        found: list[Expr] = [self.root(upper)]
        derivative = self.W(s)
        factorial = 1
        for j in range(1, k + 1):
            derivative = derivative.diff(s)
            factorial *= j
            w_j = _expr(derivative.subs(s, upper)) / factorial
            for i in range(1, j):
                w_j = w_j - found[i] * found[j - i]
            found.append(field.normal(expand(w_j)) / (2 * found[0]))
        return found[k]


class _Legendre(_Radical):
    """``W = s (1 - s)(1 - m s)``: ``ds/sqrt(W) = 2 dtheta/sqrt(1 - m sin(theta)**2)``
    with ``s = sin(theta)**2``."""

    __slots__ = ()

    def W(self, s: Expr) -> Expr:
        return s * (1 - s) * (1 - self.m * s)

    def power(self, j: int, upper: Expr) -> Expr:
        """``Integral(s**j/sqrt(W), (s, 0, upper)) = 2 J_j`` with
        ``J_j = Integral(sin(theta)**(2 j)/sqrt(1 - m sin(theta)**2), (theta, 0, phi))``,
        ``sin(phi)**2 == upper``: ``J_0 = F``, ``J_1 = (F - E)/m`` and
        the recurrence of Byrd–Friedman 310–318, which integrating
        ``d/dtheta (sin(theta)**(2j-1) cos(theta) sqrt(1 - m sin(theta)**2))``
        gives with its boundary term,

            (2j + 1) m J_{j+1} = 2j (1 + m) J_j - (2j - 1) J_{j-1}
                                 + sin(phi)**(2j-1) cos(phi) sqrt(1 - m sin(phi)**2)

        (the term vanishes for the complete integrals, ``phi = pi/2``).
        For a negative ``j`` the recurrence is read downwards and the
        result is the antiderivative regularised at ``phi = 0``: the
        boundary terms ``s**(j-1) sqrt(s (1 - s)(1 - m s))``,
        ``s = sin(phi)**2``, are the half-integer powers of ``s`` that
        diverge there, so the value at a point is the integral from
        ``0`` up to those powers, and the difference of two values is
        the integral between the points."""
        m = self.m
        phi = self.amplitude(upper)
        if phi is None:
            F = _cached(elliptic_k, (m,))
            E = _cached(elliptic_e, (m,))
        else:
            F, E = _cached(elliptic_f, (phi, m)), _cached(elliptic_e, (phi, m))
        # sin(phi)**(2k-1) cos(phi) sqrt(1 - m sin(phi)**2) = s**(k-1) sqrt(W(s))
        boundary = self.root(upper)
        values: dict[int, Expr] = {0: F, 1: (F - E) / m}
        for k in range(1, j):
            values[k + 1] = (2 * k * (1 + m) * values[k] - (2 * k - 1) * values[k - 1]
                             + upper**(k - 1) * boundary) / ((2 * k + 1) * m)
        for k in range(0, j, -1):
            values[k - 1] = (2 * k * (1 + m) * values[k] - (2 * k + 1) * m * values[k + 1]
                             + upper**(k - 1) * boundary) / (2 * k - 1)
        return 2 * values[j]

    def simple_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions) -> Optional[Expr]:
        """``c/(alpha s + beta) = (c/beta)/(1 - n s)`` with ``n = -alpha/beta``:
        the third kind, ``2 (c/beta) Pi(n; phi | m)``."""
        n = field.normal(-alpha / beta)
        phi = self.amplitude(upper)
        if phi is None:
            return 2 * c / beta * _cached(elliptic_pi, (n, self.m))
        return 2 * c / beta * _cached(elliptic_pi, (n, phi, self.m))

    def principal_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                       field: Fractions) -> Optional[Expr]:
        """Cauchy's principal value of ``2 (c/beta) Pi(n; phi | m)`` for
        ``n sin(phi)**2 > 1``, ``n = -alpha/beta > 1 > m > 0``, by the
        change of the parameter of [DLMF]_ 19.7.8,

            Pi(n; phi | m) + Pi(m/n; phi | m) = F(phi | m) + sqrt(c) R_C((c - 1)(c - m), (c - n)(c - m/n)),

        ``c = 1/sin(phi)**2``, in which ``m/n < 1`` and ``R_C(x, y)``
        with ``y < 0 < x`` is its principal value ``log((sqrt(x) +
        sqrt(x - y))/sqrt(-y))/sqrt(x - y)`` ([DLMF]_ 19.2.20); ``x - y
        = c (n - 1)(n - m)/n``, so that with ``u = sin(phi)**2``

            Pi(n; phi | m) = F(phi | m) - Pi(m/n; phi | m)
                + sqrt(n/((n - 1)(n - m))) log((sqrt(n (1 - u)(1 - m u)) + sqrt((n - 1)(n - m) u))
                                               /sqrt((n u - 1)(n - m u)))

        (the logarithm vanishes for the complete integral, ``u = 1``:
        ``Pi(n | m) = K(m) - Pi(m/n | m)``). The elliptic function of the
        core at such arguments is this value less an imaginary constant
        (the continuation around the pole); ``None`` when ``n > 1 > m >
        0`` is not known. Only this class: the amplitude is that of
        ``upper`` in ``(0, pi/2]``."""
        m = self.m
        n = field.normal(-alpha / beta)
        if _ask(n > 1, assumptions) is not True or _ask(m > 0, assumptions) is not True \
                or _ask(m < 1, assumptions) is not True:
            return None
        dual = field.normal(m / n)
        phi = self.amplitude(upper)
        if phi is None:
            return 2 * c / beta * (_cached(elliptic_k, (m,)) - _cached(elliptic_pi, (dual, m)))
        constant = field.normal((n - 1) * (n - m))
        first = field.normal(n * (1 - upper) * (1 - m * upper))
        second = field.normal(constant * upper)
        below = field.normal((n * upper - 1) * (n - m * upper))
        logarithm = log((sqrt(first) + sqrt(second)) / sqrt(below))
        return 2 * c / beta * (_cached(elliptic_f, (phi, m)) - _cached(elliptic_pi, (dual, phi, m))
                               + sqrt(n / constant) * logarithm)

    def either_side(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions, at: bool = False) -> Optional[Expr]:
        """The form of :meth:`principal_pole` with the absolute value
        under the logarithm: [DLMF]_ 19.7.8 holds on both sides of ``n u
        = 1``, ``R_C(x, y)`` being ``log((sqrt(x) + sqrt(x - y))/sqrt(y))
        /sqrt(x - y)`` for ``0 < y < x`` (19.2.18) and its principal value
        for ``y < 0`` the same with ``-y``; here ``x - y = c (n - 1)(n -
        m)/n > 0`` on both sides, for ``n > 1 > m > 0``. (``n u - 1 = n (u
        - p)``: at the pole ``n (n - m u)`` is left under the root.)"""
        m = self.m
        n = field.normal(-alpha / beta)
        if _ask(n > 1, assumptions) is not True or _ask(m > 0, assumptions) is not True \
                or _ask(m < 1, assumptions) is not True:
            return None
        dual = field.normal(m / n)
        phi = self.amplitude(upper)
        if phi is None:
            return 2 * c / beta * (_cached(elliptic_k, (m,)) - _cached(elliptic_pi, (dual, m)))
        constant = field.normal((n - 1) * (n - m))
        below = field.normal((n if at else n * upper - 1) * (n - m * upper))
        logarithm = log(self.numerator(n, constant, upper, field) / sqrt(abs_(below)))
        return 2 * c / beta * (_cached(elliptic_f, (phi, m)) - _cached(elliptic_pi, (dual, phi, m))
                               + sqrt(n / constant) * logarithm)

    def numerator(self, n: Expr, constant: Expr, upper: Expr, field: Fractions) -> Expr:
        """``sqrt(n (1 - u)(1 - m u)) + sqrt((n - 1)(n - m) u)``, the
        numerator under the logarithm of :meth:`either_side`."""
        return sqrt(field.normal(n * (1 - upper) * (1 - self.m * upper))) + sqrt(field.normal(constant * upper))

    def amplitude(self, s: Expr) -> Optional[Expr]:
        """The amplitude ``phi`` in ``(0, pi/2)`` with ``sin(phi)**2 == s``;
        ``None`` for the complete integrals (``s = 1``)."""
        return None if s == 1 else asin(sqrt(s))


class _LegendreCosine(_Legendre):
    """The antiderivatives of :class:`_Legendre` at the point ``s = 1 -
    tau**2`` of the cosine map as functions of ``theta = acos(tau)`` in
    ``(0, pi)``: the amplitude is ``acos(tau)`` on both sides of ``tau =
    0``, where Legendre's integrals continue (``F(phi | m) = 2 K(m) -
    F(pi - phi | m)`` beyond ``pi/2``), and the boundary terms
    ``sin(theta)**(2k-1) cos(theta) sqrt(1 - m sin(theta)**2)`` carry the
    sign of ``cos(theta) = tau``: ``sqrt(W(s))`` is ``tau sqrt(s (1 - m
    s))``. One form for an end whose side of ``tau = 0`` is not known."""

    __slots__ = ('tau',)

    def __init__(self, m: Expr, tau: Expr) -> None:
        super().__init__(m)
        self.tau: Final[Expr] = tau

    def root(self, s: Expr) -> Expr:
        return self.tau * sqrt(s * (1 - self.m * s))

    def principal_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                       field: Fractions) -> Optional[Expr]:
        # (the form of the principal value is that of an amplitude in (0, pi/2])
        return None

    def either_side(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions, at: bool = False) -> Optional[Expr]:
        # (at the pole the numerator may vanish, and what is left of the
        # logarithm is another number on each side of tau = 0)
        return None if at else super().either_side(c, alpha, beta, upper, assumptions, field)

    def numerator(self, n: Expr, constant: Expr, upper: Expr, field: Fractions) -> Expr:
        """The numerator of :meth:`_Legendre.numerator` with ``sqrt(1 -
        u)`` written ``tau``: beyond ``pi/2`` the integrals are twice
        the complete ones, without a logarithm, less those at ``pi -
        phi``, so that the logarithm changes its sign with ``tau``, and
        the product of the sum and the difference of the two roots is
        ``(n u - 1)(n - m u)`` up to its sign, the square of the
        denominator."""
        return abs_(self.tau * sqrt(field.normal(n * (1 - self.m * upper))) + sqrt(field.normal(constant * upper)))

    def amplitude(self, s: Expr) -> Optional[Expr]:
        return acos(self.tau)


class _Elementary(_Radical):
    """``W = s (1 - m s)``, the radicand left by the odd part of the
    cosine map: the integrals are elementary."""

    __slots__ = ()

    def W(self, s: Expr) -> Expr:
        return s * (1 - self.m * s)

    def power(self, j: int, upper: Expr) -> Expr:
        """``I_j = Integral(s**j/sqrt(s (1 - m s)), (s, 0, u))``:
        ``I_0 = 2 asin(sqrt(m u))/sqrt(m)`` and, from
        ``d/ds (s**j sqrt(W)) = ((j + 1/2) s**j - (j + 1) m s**(j+1))/sqrt(W)``,
        ``(j + 1) m I_{j+1} = (j + 1/2) I_j - u**j sqrt(W(u))``, read
        downwards for the negative powers (regularised at ``0`` as in
        :meth:`_Legendre.power`)."""
        m = self.m
        boundary = sqrt(self.W(upper))
        values: dict[int, Expr] = {0: 2 * asin(sqrt(m * upper)) / sqrt(m)}
        for k in range(0, j):
            values[k + 1] = ((k + _HALF) * values[k] - upper**k * boundary) / ((k + 1) * m)
        for k in range(-1, j - 1, -1):
            values[k] = ((k + 1) * m * values[k + 1] + upper**k * boundary) / (k + _HALF)
        return values[j]

    def simple_pole(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions) -> Optional[Expr]:
        """``Integral(c/((alpha s + beta) sqrt(s (1 - m s))), (s, 0, u))``
        through ``t = 1/(s - p)``, ``p = -beta/alpha`` (outside the range):
        ``ds/((s - p) sqrt(W)) = -sign(s - p) dt/sqrt(A t**2 + B t + C)`` with
        ``A = W(p)``, ``B = W'(p)``, ``C = -m`` and ``B**2 - 4 A C = 1``, a
        logarithm when ``A > 0`` (``0 < p < 1/m``) and an arcsine when
        ``A < 0``. The value is an antiderivative continued through the
        pole (the sign of ``s - p`` is that at the point, the constant
        that at ``0``): it is used in differences of points on the same
        side."""
        m = self.m
        p = field.normal(-beta / alpha)
        A = field.normal(self.W(p))
        B = field.normal(1 - 2 * m * p)
        # sign(s - p) at the point
        far = _ask(upper > p, assumptions)
        if far is None:
            return None
        sigma: Expr = Integer(1) if far else Integer(-1)
        # the primitive written at the point s itself: with t = 1/(s - p),
        # W quadratic gives A t**2 + B t - m = W(s)/(s - p)**2 exactly and
        # 2 A t + B = (2 A + B (s - p))/(s - p); at s = 0, a root of W, the
        # radical vanishes and 2 A + B (0 - p) = p, so the values at 0 are
        # exact (the bug: sqrt(W(0)) written as a nested radical which
        # SymPy does not see is 0 left log(-(-1 + 2 sqrt(A) epsilon)) for
        # the later rationalisation to trip over, giving log(-1) or zoo at
        # random from the random points of the factorisation inside it)
        W_upper = field.normal(self.W(upper))
        radical: Expr = Integer(0) if W_upper == 0 else sqrt(W_upper)
        linear = field.normal(2 * A + B * (upper - p))
        if _ask(A > 0, assumptions) is True:
            # 0 < p < 1/m: (2 A t + B)**2 - 4 A (A t**2 + B t - m) = 1 makes
            # log|2 A t + B + 2 sqrt(A) sqrt(...)| the primitive, and 2 A t + B
            # has the sign of s - p: the primitive at s is
            # log((2 A + B (s - p) + 2 sigma sqrt(A) sqrt(W(s)))/(sigma (s - p)))
            # /sqrt(A), continued through the pole with sigma the sign of
            # s - p at the point, and 0 at s = 0
            at_upper = log((linear + 2 * sigma * sqrt(A) * radical) / field.normal(sigma * (upper - p))) / sqrt(A)
            at_zero: Expr = Integer(0)
        elif _ask(A < 0, assumptions) is True:
            # -asin(2 A t + B)/sqrt(-A), which is asin(1)/sqrt(-A) at s = 0
            at_upper = -asin(field.normal(linear / (upper - p))) / sqrt(field.normal(-A))
            at_zero = pi / (2 * sqrt(field.normal(-A)))
        else:
            return None
        return -sigma * c / alpha * (at_upper - at_zero)

    def either_side(self, c: Expr, alpha: Expr, beta: Expr, upper: Expr, assumptions: Assumptions,
                    field: Fractions, at: bool = False) -> Optional[Expr]:
        """The logarithm of :meth:`simple_pole` for ``A = W(p) > 0``: with
        ``d = s - p`` and ``L = 2 A + B d`` it is ``L**2 - 4 A W(s) =
        d**2``, ``L > 0`` off the pole, and the two forms are ``-log((L +
        2 sqrt(A W(s)))/Abs(d))/sqrt(A)``, 0 at ``s = 0``."""
        m = self.m
        p = field.normal(-beta / alpha)
        A = field.normal(self.W(p))
        if _ask(A > 0, assumptions) is not True:
            return None
        distance: Expr = Integer(1) if at else field.normal(upper - p)
        W_upper = field.normal(self.W(upper))
        radical: Expr = Integer(0) if W_upper == 0 else sqrt(W_upper)
        linear = field.normal(2 * A + (1 - 2 * m * p) * (upper - p))
        return -c / alpha * log((linear + 2 * sqrt(A) * radical) / abs_(distance)) / sqrt(A)


def legendre_reduction(reduction: Reduction, assumptions: Assumptions = None) -> Optional[Expr]:
    """``Integral(Q(s)/sqrt(s*(1 - s)*(1 - m*s)), (s, lower, upper))`` in
    Legendre's integrals, from the partial fractions of ``Q``; ``None``
    for a divergent integral (a pole of ``Q`` inside the range or at an
    endpoint that is a root of the radicand).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.integrals.elliptic import Reduction, legendre_reduction
    >>> s = Symbol('s', positive=True)
    >>> m = Symbol('m', positive=True)
    >>> legendre_reduction(Reduction(1, m, s, 0, 1))
    2*elliptic_k(m)
    >>> legendre_reduction(Reduction(s, m, s, 0, 1))
    2*(-elliptic_e(m) + elliptic_k(m))/m
    """
    Q, m, s = reduction.Q, reduction.m, reduction.s
    lower, upper = reduction.lower, reduction.upper
    field = constant_field([Q, m, lower, upper], [s])
    if lower == 0 and _pole_at_zero(Q, s, field):
        return None
    total: Expr = Integer(0)
    radical = _Legendre(m)
    for bound, sign in ((upper, 1), (lower, -1)):
        value = _from_zero(Q, s, bound, radical, assumptions, lower, upper, field)
        if value is None:
            return None
        total = total + sign * value
    return _reveal(total)


def _pole_at_zero(Q: Expr, s: Symbol, field: Fractions) -> bool:
    found = field.has_pole(Q, Integer(0))
    if found is not None:
        return found
    _, denominator = cancel(Q).as_numer_denom()
    return denominator.subs(s, 0) == 0


def _from_zero(Q: Expr, s: Symbol, point: Expr, radical: _Radical, assumptions: Assumptions,
               lower: Expr, upper: Expr, field: Fractions, mirrors: Sequence[Expr] = (),
               collected: bool = True, regular: bool = False) -> Optional[Expr]:
    """The antiderivative of ``Q(s)/sqrt(W(s))`` at ``s = point``,
    normalised to vanish at ``s = 0``: the integral from ``0`` when it
    converges, and with a pole of ``Q`` at ``0`` the regularised value
    of :meth:`_Radical.power`. The value is used in the difference of
    two points, ``lower`` and ``upper``: ``None`` when a pole of ``Q``
    other than ``0`` may lie between them (a divergent integral); a
    pole between ``0`` and ``lower`` is allowed, the antiderivatives
    continue through it with the same constant on the far side. The
    partial fractions of ``Q`` are those of the ``field`` of the
    constants.

    ``mirrors`` are poles of ``Q`` which may lie strictly between
    ``lower`` and ``upper``, the ``point`` being one of the two: the
    poles of a part of the cosine map which are not poles of the
    integrand on this range (:class:`_CosineParts`). The value is then
    the finite part of the integral from ``0``, in which a multiple pole
    is reduced by the same boundary terms on both sides and the simple
    pole left is Cauchy's principal value
    (:meth:`_Radical.principal_pole`): the singular terms of the two
    parts cancel in their sum, an antiderivative of a function which is
    regular there, and what is left is the same function on both sides
    of the pole.

    ``regular``: the function whose parts are integrated has no pole on
    the range at all. A pole of ``Q`` which the assumptions do not place
    is then outside the range or a mirror, and the finite part in the
    one form which holds in both cases (:meth:`_Radical.either_side`) is
    used, off the values of the parameter at which the pole is the
    ``point`` itself (:func:`_off_the_pole`). When it is the ``point``,
    the value is the constant term of the expansion of the antiderivative
    at the pole ``p`` in powers and the logarithm of ``s - p``: the
    other terms cancel between the parts, whose sum is regular."""
    if point == 0:
        return Integer(0)
    parts = field.partial_fractions(Q)
    if parts is None:
        return None
    places: list[int] = []
    for alpha, beta, _ in parts.poles:
        # (every pole against the range before any of them is reduced:
        # a range with the mirror image of a pole is given up at once)
        place = _OUTSIDE
        if beta != 0 and _ask((alpha * lower + beta) * (alpha * upper + beta) > 0, assumptions) is not True:
            if _mirror_inside(alpha, beta, point, lower, upper, assumptions, field, mirrors):
                place = _MIRRORED
            elif regular and point != 1 and field.is_zero(alpha * point + beta) is True:
                place = _AT
            elif regular and _off_the_pole(field.normal(alpha * point + beta), assumptions):
                place = _EITHER
            else:
                return None
        places.append(place)
    total: Expr = Integer(0)
    for j, c in sorted(parts.polynomial.items()):
        total = total + c * radical.power(j, point)
    for (alpha, beta, powers), place in zip(parts.poles, places):
        for k, c in sorted(powers.items()):
            value = _pole_from_zero(c, alpha, beta, k, s, point, radical, assumptions, lower, upper, field,
                                    mirrors, place, regular)
            if value is None:
                return None
            total = total + value
    # (the lower orders of a multiple pole are collected with the sum
    # they go into, once)
    return field.collect(total) if collected else total


#: where a pole of a part lies against the range (:func:`_from_zero`):
#: outside it, strictly inside it as the mirror image of a pole of the
#: integrand, one or the other with the value of the parameter, or the
#: mirror image at the point itself
_OUTSIDE: Final[int] = 0
_MIRRORED: Final[int] = 1
_EITHER: Final[int] = 2
_AT: Final[int] = 3


def _off_the_pole(difference: Expr, assumptions: Assumptions) -> bool:
    """Whether the points of the parameter at which ``difference`` (a
    point less a pole) vanishes are found, isolated: they are left out
    of the value of the call of :func:`elliptic_integral` under way
    (:class:`_Exceptional`)."""
    if _ask(difference > 0, assumptions) is not None:
        return True
    if not _EXCEPTIONAL:
        return False
    interval = _interval_of(difference, _numeric_values(assumptions)[1])
    if interval is None:
        return False
    parameter, lower, upper, squares = interval
    points = zeros_on_interval(difference, parameter, lower, upper, squares)
    if points is None:
        return False
    for point in points:
        _EXCEPTIONAL[-1].conditions[Ne(parameter, point)] = None
    return True


def _mirror_inside(alpha: Expr, beta: Expr, point: Expr, lower: Expr, upper: Expr, assumptions: Assumptions,
                   field: Fractions, mirrors: Sequence[Expr]) -> bool:
    """Whether the root of ``alpha s + beta`` is one of the ``mirrors``
    and lies strictly between ``lower`` and ``upper``, of which the
    ``point`` is one."""
    if point != lower and point != upper:
        return False
    if not any(field.is_zero(alpha * mirror + beta) is True for mirror in mirrors):
        return False
    return _ask((alpha * lower + beta) * (alpha * upper + beta) < 0, assumptions) is True


def _pole_from_zero(c: Expr, alpha: Expr, beta: Expr, k: int, s: Symbol, upper: Expr, radical: _Radical,
                    assumptions: Assumptions, range_lower: Expr, range_upper: Expr,
                    field: Fractions, mirrors: Sequence[Expr] = (), place: int = 0,
                    regular: bool = False) -> Optional[Expr]:
    """``c/(alpha s + beta)**k`` from :func:`_from_zero`, which has
    placed the pole against the range (``place``: :data:`_OUTSIDE` it,
    :data:`_MIRRORED` strictly inside it, or :data:`_EITHER`): a multiple pole reduced to lower ones by
    integrating ``d/ds (sqrt(W)/D**(k-1))``, ``D = alpha s + beta``:
    ``Integral(N/(D**k sqrt(W)), (s, 0, u)) = 2 sqrt(W(u))/D(u)**(k-1)``
    with ``N = W' D - 2 (k - 1) alpha W``, whose leading partial fraction
    is ``N(p)/D**k`` at the pole ``p``."""
    if beta == 0:
        # c/(alpha s)**k: the negative powers, regularised at s = 0
        return c / alpha**k * radical.power(-k, upper)
    if k == 1:
        if place in (_EITHER, _AT):
            return radical.either_side(c, alpha, beta, upper, assumptions, field, place == _AT)
        mirrored = place == _MIRRORED
        if mirrored:
            beyond = upper == range_upper
        else:
            # a pole between 0 and the range: both ends are beyond it
            beyond = range_lower != 0 and _ask(beta * (alpha * range_lower + beta) < 0, assumptions) is True
        if beyond:
            # the principal value: real, where the elliptic integral of
            # the third kind beyond its pole is the principal value less
            # an imaginary constant, which the difference of two points
            # beyond the pole loses only up to the rounding (and the
            # numbers of such a value cost the working precision twice)
            principal = radical.principal_pole(c, alpha, beta, upper, assumptions, field)
            if principal is not None or mirrored:
                return principal
        return radical.simple_pole(c, alpha, beta, upper, assumptions, field)
    reduced = field.pole_reduction(radical.W(s), alpha, beta, k)
    if reduced is None:
        return None
    leading, rest = reduced
    order = k - 1
    if leading == 0:
        # the pole is a root of W (the image of a pole of the integrand
        # at t = 0, s = 1): D**(-k) is the leading term of the
        # derivative of sqrt(W)/D**k, not of sqrt(W)/D**(k - 1) (the
        # bug: sqrt(t**3 + t - 68)/(t + 3)**4 over (0, oo) had no value)
        at_root = field.root_reduction(radical.W(s), alpha, beta, k)
        if at_root is None or at_root[0] == 0:
            return None
        leading, rest = at_root
        order = k
    lower_orders = _from_zero(rest, s, upper, radical, assumptions, range_lower, range_upper, field, mirrors,
                              False, regular)
    if lower_orders is None:
        return None
    if place == _AT:
        boundary = 2 * radical.boundary(upper, order, field) / alpha**order
    else:
        boundary = 2 * radical.root(upper) / field.normal(alpha * upper + beta)**order
    return c / leading * (boundary - lower_orders)


# ---------------------------------------------------------------------------
# The entry point

def elliptic_integral(f: ExprLike, x: Symbol, a: ExprLike, b: ExprLike,
                      assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for ``f = R(x) * P(x)**(+-1/2)``, ``P`` a
    cubic or a quartic with real roots, with one pair of complex roots,
    or with two (a quartic without real roots, over any range of the
    line), in Legendre's elliptic integrals; also the trigonometric
    forms ``Q(sin(x)**2) * (1 - m sin(x)**2)**(+-1/2)`` over ``(0, phi)``.
    ``None`` when the integral is not of this kind, the roots cannot be
    ordered, the range crosses a root of ``P`` (cut it there first), or
    the integral diverges at a pole of ``R``. (A range which holds the
    mirror image of a pole of ``R`` under the even-odd split of the
    complex cases, without the pole itself, has its value by the finite
    parts of the two.)

    Examples
    ========

    >>> from sympy_extras.core import symbols, sqrt, oo, S
    >>> from sympy_extras.integrals.elliptic import elliptic_integral
    >>> x = symbols('x')
    >>> elliptic_integral(1/sqrt(x*(1 - x)*(4 - x)), x, 0, 1)
    ConditionalValue(elliptic_k(1/4))
    >>> elliptic_integral(x/sqrt(x*(1 - x)*(4 - x)), x, 0, S.Half)
    ConditionalValue(-4*elliptic_e(pi/4, 1/4) + 4*elliptic_f(pi/4, 1/4))
    >>> elliptic_integral(1/sqrt((x**2 + 1)*(x + 2)*(3 - x)), x, -2, 3)
    ConditionalValue(2**(3/4)*sqrt(5)*elliptic_k(sqrt(2)/4 + 1/2)/5)
    >>> elliptic_integral(1/sqrt((x**2 + 1)*(x**2 + 4)), x, -oo, oo)
    ConditionalValue(elliptic_k(3/4))
    """
    f_, a_, b_ = to_expr(f), to_expr(a), to_expr(b)
    _forget_functions()
    if f_.has(*_TRIGONOMETRIC):
        return _trigonometric(f_, x, a_, b_, assumptions)
    scaled = _scaled_binomial(f_, x, a_, b_)
    if scaled is not None:
        f_, x, a_, b_ = scaled
    collector = _Exceptional()
    _EXCEPTIONAL.append(collector)
    try:
        found = _reduce(f_, x, a_, b_, assumptions, 0)
        if found is None:
            # (nothing of the first attempt is in the value)
            collector.settled = True
            found = _by_signs(f_, x, a_, b_, assumptions)
    finally:
        _EXCEPTIONAL.remove(collector)
    if found is None:
        found = _by_a_quadratic_root(f_, x, a_, b_, assumptions)
        # (Legendre's normal forms whose roots the reductions cannot order,
        # a modulus with parameters, by x = sin(theta))
        return found if found is not None else sine_substitution(f_, x, a_, b_, assumptions)
    # the isolated values of the parameter at which a quantity of the
    # reduction is not defined (a pole of the integrand sent to
    # infinity by the substitution): the value holds off them
    condition = and_(found.condition, *collector.conditions)
    return SettledValue(found.value, condition) if collector.settled else ConditionalValue(found.value, condition)


def quadratic_cube_root(value: Expr) -> Optional[Expr]:
    """The real cube root ``u + v*sqrt(d)`` of ``value = p + q*sqrt(d)``
    with rational ``p``, ``q`` (not zero), ``u``, ``v`` and a positive
    integer ``d``; ``None`` when ``value`` is not of this form or has no
    such root. The norm gives ``u**2 - d*v**2 = n`` with ``n**3 = p**2 -
    d*q**2``, the rational part of the cube ``4*u**3 - 3*n*u = p``, a
    cubic whose rational roots are tried, and its irrational part ``v =
    q/(4*u**2 - n)``; the root found is checked by its cube.

    >>> from sympy_extras.core import sqrt
    >>> from sympy_extras.integrals.elliptic import quadratic_cube_root
    >>> quadratic_cube_root(10 - 6*sqrt(3))
    1 - sqrt(3)
    >>> quadratic_cube_root(10 + 6*sqrt(3))
    1 + sqrt(3)
    >>> quadratic_cube_root(1 + sqrt(2)) is None
    True
    """
    rational: Rational = Integer(0)
    irrational: Optional[tuple[Rational, Integer]] = None
    for term in expand(value).as_ordered_terms():
        if isinstance(term, Rational):
            rational = term
            continue
        coefficient, radical = term.as_coeff_Mul()
        if irrational is not None or not isinstance(coefficient, Rational) or not isinstance(radical, Pow) \
                or radical.exp != _HALF:
            return None
        base = radical.base
        if not isinstance(base, Integer) or base.p <= 0:
            return None
        irrational = (coefficient, base)
    if irrational is None or irrational[0] == 0:
        return None
    q, d = irrational
    norm = rational**2 - d * q**2
    n = _rational_cube_root(norm) if isinstance(norm, Rational) else None
    if n is None:
        return None
    unknown = _fresh('u')
    try:
        candidates = roots(Poly(4 * unknown**3 - 3 * n * unknown - rational, unknown), multiple=True, filter='Q')
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    if not isinstance(candidates, list):
        return None
    for u in candidates:
        if not isinstance(u, Rational) or 4 * u**2 - n == 0:
            continue
        found = u + q / (4 * u**2 - n) * sqrt(d)
        if expand(found**3 - value) == 0:
            return found
    return None


def _rational_cube_root(q: Rational) -> Optional[Rational]:
    """The rational cube root of a rational number, when it has one."""
    def integer_root(n: int) -> Optional[int]:
        k = round(abs(n) ** (1.0 / 3.0))
        for candidate in (k - 1, k, k + 1):
            if candidate >= 0 and candidate**3 == abs(n):
                return candidate if n >= 0 else -candidate
        return None

    numerator, denominator = integer_root(q.p), integer_root(q.q)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return Rational(numerator, denominator)


def _scaled_binomial(f: Expr, x: Symbol, a: Expr, b: Expr) -> Optional[tuple[Expr, Symbol, Expr, Expr]]:
    """``Integral(f, (x, a, b))`` without parameters, for an ``f`` with
    the half powers of one binomial cubic ``alpha*x**3 + beta`` whose
    real root ``rho`` is ``u + v*sqrt(d)`` (:func:`quadratic_cube_root`
    of ``-beta/alpha``, which is not rational), in the variable ``y =
    x/|rho|``: the cubic is ``|rho|**3 * alpha*(y**3 - sign(rho))``, with
    rational roots and factors, and ``sqrt(d)`` is a constant of the
    rational part alone. The integrand, the variable and the ends of
    the range; ``None`` for any other integral. (The bug: the values of
    ``sqrt(t**3 - a)/(t + 2)**3`` over ``(1, oo)`` at ``a = 10 -
    6*sqrt(3)`` and ``a = 10 + 6*sqrt(3)``, where the reduction in the
    parameter sends the pole to infinity, were not found: the cubic has
    no factor over the rational numbers, and its coefficients are not
    rational.)"""
    if f.free_symbols - {x} or a.free_symbols or b.free_symbols:
        return None
    nodes = [node for node in f.atoms(Pow)
             if isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 2 and node.base.has(x)]
    bases = {node.base for node in nodes}
    if len(bases) != 1:
        return None
    (P,) = bases
    coefficients = _coefficients(expand(P), x)
    if coefficients is None or set(coefficients) != {0, 3}:
        return None
    alpha, beta = coefficients[3], coefficients[0]
    cube = radsimp(-beta / alpha)
    if isinstance(cube, Rational):
        return None
    rho = quadratic_cube_root(cube)
    if rho is None:
        return None
    sign = _sign_of(rho, None)
    if sign is None:
        return None
    size = rho if sign > 0 else -rho
    y = _fresh('y')
    rule: dict[Basic, Basic] = {}
    for node in nodes:
        rule[node] = size**(3 * node.exp) * pow(alpha * (y**3 - sign), node.exp)
    rule[x] = size * y
    g = _expr(f.xreplace(rule)) * size
    ends: list[Expr] = []
    for end in (a, b):
        ends.append(end if isinstance(end, (Infinity, NegativeInfinity)) else radsimp(end / size))
    return g, y, ends[0], ends[1]


def _sign_of(value: Expr, assumptions: Assumptions) -> Optional[int]:
    """The sign of a real number which is not zero: of a number by its
    value at sixty digits with a margin, of an expression in the
    parameters by the assumptions; ``None`` when it is not decided."""
    if not value.free_symbols:
        approximation = reliable_value(value, 60)
        if not isinstance(approximation, Float) or abs(approximation) < Float(10)**(-40):
            return None
        return 1 if bool(approximation > 0) else -1
    try:
        positive, negative = value > 0, value < 0
    except TypeError:
        return None
    if _ask(positive, assumptions) is True:
        return 1
    if _ask(negative, assumptions) is True:
        return -1
    return None


def _by_signs(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` for ``f = R(x) * prod(B_i(x)**(n_i/2))``
    over a range on which the polynomials ``B_i`` under the square roots
    change their signs or are negative: the range is cut at the real
    roots of their product inside it, and on each piece every root of a
    negative number is the principal one, ``(-u)**(n/2) = I**n *
    u**(n/2)`` for ``u > 0``, so that the piece is ``I**n`` times an
    integral with a positive radicand (:func:`_reduce`). ``1/sqrt(x**3 -
    8)`` over ``(0, 3)`` is ``-I`` times the integral of ``1/sqrt(8 -
    x**3)`` over ``(0, 2)`` plus the integral over ``(2, 3)``. ``None``
    when the real roots are not found or not ordered against the range
    by the assumptions, a sign is not decided, or a piece has no
    reduction (the integral diverges at a pole of ``R``)."""
    constant, rest = f.as_independent(x, as_Add=False)
    found = radicand(rest, x)
    if found is None:
        return None
    _, P, _ = found
    roots_ = real_roots(P, x, assumptions)
    if roots_ is None:
        factors = _complex_factors(P, x, assumptions)
        if factors is None or factors.facts:
            return None
        roots_ = factors.roots
    lower, upper = _position(a, roots_, assumptions), _position(b, roots_, assumptions)
    if lower is None or upper is None or lower > upper or (lower == upper and lower % 2 == 0):
        return None
    points: list[Expr] = [a] + [r for i, r in enumerate(roots_) if lower < 2 * i < upper] + [b]
    first = lower if lower % 2 else lower + 1
    n = len(roots_)
    total: Expr = Integer(0)
    for k, (lo, hi) in enumerate(zip(points[:-1], points[1:])):
        cell = first + 2 * k
        # a point inside the cell of the roots which holds the piece
        if cell == -1:
            inside = roots_[0] - 1
        elif cell == 2 * n - 1:
            inside = roots_[-1] + 1
        else:
            inside = (roots_[(cell - 1) // 2] + roots_[(cell + 1) // 2]) / 2
        phase: Expr = Integer(1)
        piece: Expr = Integer(1)
        for factor_ in Mul.make_args(rest):
            if isinstance(factor_, Pow) and factor_.has(x) and isinstance(factor_.exp, Rational) \
                    and factor_.exp.q == 2:
                sign = _sign_of(cancel(_expr(factor_.base.subs(x, inside))), assumptions)
                if sign is None:
                    return None
                if sign < 0:
                    phase = phase * I**factor_.exp.p
                    piece = piece * pow(-factor_.base, factor_.exp)
                    continue
            piece = piece * factor_
        value = _reduce(piece, x, lo, hi, assumptions, 0)
        if value is None or value.condition is not true:
            return None
        total = total + phase * value.value
    return ConditionalValue(constant * total)


def _by_a_quadratic_root(f: Expr, x: Symbol, a: Expr, b: Expr,
                         assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``Integral(f, (x, a, b))`` with one parameter ``r`` in an interval
    on which a factor ``A(x) + r*B(x)`` of the radicand, quadratic in
    ``x``, has two real roots: in the one ``rho`` of them as the
    parameter, ``r = -A(rho)/B(rho)``, the other root and the
    coefficients are rational functions, where the roots in ``r`` have a
    square root which the reductions do not compare (the bugs:
    ``sqrt(x*(x**2 - r))`` over ``(1, 2)`` and ``x/(sqrt((x - 1)*(x**2 +
    r*x + 1))*(x + 2))`` over ``(0, 2)`` for ``r < -2`` had no value).
    ``r`` is a monotone function of ``rho`` there (two values of ``rho``
    of one ``r`` are the two roots), so that the interval of ``rho`` has
    the images of the ends, which must be rational or infinite."""
    if a.free_symbols or b.free_symbols:
        return None
    parameters = f.free_symbols - {x}
    if len(parameters) != 1:
        return None
    (r,) = parameters
    if not isinstance(r, Symbol) or isinstance(r, Dummy) and r in _FUNCTION_VALUES:
        return None
    interval = _interval_of(r, assumptions)
    found = radicand(f.as_independent(x, as_Add=False)[1], x)
    if interval is None or found is None:
        return None
    _, below, above, _ = interval
    factored = _factor_list(found[1], x)
    if factored is None:
        return None
    for factor_, _ in factored[1]:
        if _degree(factor_, x) != 2 or not factor_.has(r):
            continue
        A = _expr(factor_.subs(r, 0))
        B = _expr(expand(factor_.subs(r, 1) - A))
        if B == 0 or expand(factor_ - A - r * B) != 0:
            continue
        solutions = _low_degree_roots(factor_, x)
        discriminant = _discriminant(factor_, x)
        leading = _expr(Poly(factor_, x).LC())
        if solutions is None or len(solutions) != 2 or _ask(discriminant > 0, assumptions) is not True \
                or (leading.has(r) and _ask(leading > 0, assumptions) is None):
            continue
        for root_ in solutions:
            ends = [_rational_limit(root_, r, below, '+'), _rational_limit(root_, r, above, '-')]
            lower, upper = ends[0], ends[1]
            if lower is None or upper is None or lower == upper:
                continue
            if lower == oo or upper == -oo or (lower != -oo and upper != oo and lower > upper):
                lower, upper = upper, lower
            rho = Dummy('rho', positive=True) if lower != -oo and lower >= 0 else \
                Dummy('rho', negative=True) if upper != oo and upper <= 0 else Dummy('rho', real=True)
            image = cancel(-A.subs(x, rho) / B.subs(x, rho))
            g = _with_factored_radicands(f, x, {r: image})
            facts: list[Boolean] = [rho > lower] if lower != -oo else []
            if upper != oo:
                facts.append(rho < upper)
            value = elliptic_integral(g, x, a, b, facts)
            if value is None:
                continue
            conditions: list[Boolean] = []
            for part in And.make_args(value.condition):
                if part is true:
                    continue
                if not isinstance(part, Ne) or part.lhs != rho or part.rhs.free_symbols:
                    return None
                conditions.append(Ne(r, radsimp(expand(image.subs(rho, part.rhs)))))
            return ConditionalValue(_expr(value.value._xreplace_evaluated({rho: root_})), and_(*conditions))
    return None


def _discriminant(quadratic: Expr, x: Symbol) -> Expr:
    c2, c1, c0 = (_expr(c) for c in Poly(quadratic, x).all_coeffs())
    return _expr(expand(c1**2 - 4 * c2 * c0))


def _rational_limit(root_: Expr, r: Symbol, end: Optional[Fraction], direction: str) -> Optional[Expr]:
    """The limit of a root at an end of the interval of the parameter
    (``None``: an infinite one, the lower one from the ``direction``
    ``'+'``), when it is rational or infinite."""
    from .antiderivative import one_sided_limit
    point: Expr
    if end is None:
        point = -oo if direction == '+' else oo
    else:
        point = Rational(end.numerator, end.denominator)
    value = attempt(lambda: one_sided_limit(root_, r, point, direction), _budget(), native=True)
    return value if isinstance(value, Rational) or value in (oo, -oo) else None


def _with_factored_radicands(f: Expr, x: Symbol, rule: dict[Symbol, Expr]) -> Expr:
    """``f`` with the parameters replaced, the polynomials under its
    square roots written as products (equal ones: no root changes)."""
    result: Expr = Integer(1)
    for factor_ in Mul.make_args(f):
        replaced = _expr(factor_.subs(rule))
        if isinstance(factor_, Pow) and factor_.has(x) and isinstance(factor_.exp, Rational) and factor_.exp.q == 2:
            replaced = pow(factor(cancel(_expr(factor_.base.subs(rule)))), factor_.exp)
        result = result * replaced
    return result


def _reduce(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions, depth: int) -> Optional[ConditionalValue]:
    if depth > _MAX_DEPTH:
        return None
    constant, rest = f.as_independent(x, as_Add=False)
    found = radicand(rest, x)
    if found is None:
        return None
    R, P, e = found
    # an even radicand first: its own roots may be complex (1 - x**4)
    even = _even_reduction(R, P, e, x, a, b, assumptions, depth)
    if even is not None:
        return even.scaled(constant)
    roots_ = real_roots(P, x, assumptions)
    if roots_ is None:
        complex_ = _complex_reduction(R, P, e, x, a, b, assumptions, depth)
        if complex_ is None:
            if _EXCEPTIONAL:
                _EXCEPTIONAL[-1].settled = False
            complex_ = _two_pairs_reduction(R, P, e, x, a, b, assumptions)
        return None if complex_ is None else complex_.scaled(constant)
    # (the points at which the values of the other reductions are not
    # defined are not looked for here)
    if _EXCEPTIONAL:
        _EXCEPTIONAL[-1].settled = False
    lo_cell, hi_cell = _position(a, roots_, assumptions), _position(b, roots_, assumptions)
    if lo_cell is None or hi_cell is None:
        return None
    cell = lo_cell if lo_cell % 2 else lo_cell + 1
    if hi_cell not in (cell, cell + 1):
        return None
    n = len(roots_)
    if n == 4 and cell in (-1, 2 * n - 1):
        inverted = _inverted_reduction(R, P, e, x, roots_, a, b, cell, assumptions, depth)
        return None if inverted is None else inverted.scaled(constant)
    reduction = _reduce_on_cell(R, P, e, x, roots_, a, b, cell, assumptions)
    if reduction is None:
        return None
    value = legendre_reduction(reduction, assumptions)
    if value is None:
        return None
    return ConditionalValue(constant * value)


def _even_reduction(R: Expr, P: Expr, e: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                    depth: int) -> Optional[ConditionalValue]:
    """``y = x**2`` for an even radicand and an even ``R`` on a range of
    nonnegative numbers: ``R(x) P(x)^e dx = R(sqrt(y)) (y P(sqrt(y)))^e
    y^(-e-1/2) dy / 2``, the new radicand being a cubic."""
    if P.subs(x, -x) != P or R.subs(x, -x) != R:
        return None
    if isinstance(a, NegativeInfinity) or _ask(a >= 0, assumptions) is not True:
        return None
    y = _fresh('y', positive=True)
    R_y = cancel(_expr(R.subs(x, sqrt(y))))
    P_y = cancel(_expr(P.subs(x, sqrt(y))))
    if not R_y.is_rational_function(y) or not P_y.is_polynomial(y):
        return None
    if e == -_HALF:
        # dx / sqrt(P) = dy / (2 sqrt(y P(sqrt y)))
        g = R_y * (y * P_y)**e / 2
    else:
        # sqrt(P) dx = sqrt(y P(sqrt y)) dy / (2 y)
        g = R_y * (y * P_y)**e / (2 * y)
    return _reduce(g, y, a**2, oo if isinstance(b, Infinity) else b**2, assumptions, depth + 1)


def _inverted_reduction(R: Expr, P: Expr, e: Expr, x: Symbol, roots_: Sequence[Expr], a: Expr, b: Expr,
                        cell: int, assumptions: Assumptions, depth: int,
                        factors: Optional[_ComplexFactors] = None) -> Optional[ConditionalValue]:
    """A quartic beyond its extreme root through ``u = 1/(x - r)``, which
    leaves a cubic in ``u`` over ``(0, oo)`` (or a part of it). With the
    ``factors`` of a radicand with a complex pair the cubic is built from
    them, ``lam (r - r') C (u + 1/(r - r')) ((u - p')**2 + q'**2)`` with
    ``C = (r - p)**2 + q**2``, ``p' = -(r - p)/C``, ``q'**2 = q**2/C**2``
    (``cancel`` does not read the relation of an algebraic root)."""
    u = _fresh('u', positive=True)
    upper_cell = cell == 2 * len(roots_) - 1
    r = roots_[-1] if upper_cell else roots_[0]
    X = r + 1 / u if upper_cell else r - 1 / u
    factors_u: Optional[_ComplexFactors] = None
    if factors is None:
        # dx = -du/u**2, P(r + 1/u) = u**(-4) P_u(u)
        P_u = cancel(_expr(P.subs(x, X)) * u**4)
    else:
        other = factors.roots[0] if upper_cell else factors.roots[1]
        # (x - other) = ((r - other) u +- 1)/u, (x - p)**2 + q**2 = C ((u - p')**2 + q'**2)/u**2
        C = (r - factors.p)**2 + factors.q2
        p_u = -(r - factors.p) / C if upper_cell else (r - factors.p) / C
        q2_u = factors.q2 / C**2
        root_u = -1 / (r - other)
        lam_u = factors.lam * (r - other) * C
        P_u = lam_u * (u - root_u) * ((u - p_u)**2 + q2_u)
        factors_u = _ComplexFactors(lam_u, [root_u], p_u, q2_u, factors.facts)
    R_u = cancel(_expr(R.subs(x, X)))
    g = R_u * P_u**e * u**(-4 * e - 2)
    if upper_cell:
        # x from a to b means u from 1/(b - r) down to 1/(a - r): the sign of dx flips the bounds
        lower: Expr = Integer(0) if isinstance(b, Infinity) else 1 / (b - r)
        upper: Expr = oo if a == r else 1 / (a - r)
    else:
        lower = Integer(0) if isinstance(a, NegativeInfinity) else 1 / (r - a)
        upper = oo if b == r else 1 / (r - b)
    if not P_u.is_polynomial(u):
        return None
    if factors_u is not None:
        # straight to the cosine map: re-reading the radicand would split
        # the positive constant of the leading coefficient off P_u, which
        # the factors carry already
        return _complex_reduction(R_u * u**(-4 * e - 2), P_u, e, u, lower, upper, assumptions, depth + 1,
                                  factors_u)
    return _reduce(g, u, lower, upper, assumptions, depth + 1)


# ---------------------------------------------------------------------------
# Two complex roots

class _ComplexFactors:
    """``P = lam * prod(x - r) * ((x - p)**2 + q2)`` with one or two real
    roots ``r`` in increasing order and ``q2 > 0``; ``facts`` are the
    values of the dummies standing for algebraic numbers (see
    :func:`_ask`)."""

    __slots__ = ('lam', 'roots', 'p', 'q2', 'facts', 'algebraic')

    def __init__(self, lam: Expr, roots_: list[Expr], p: Expr, q2: Expr,
                 facts: Optional[list[Boolean]] = None,
                 algebraic: Optional[tuple[Symbol, list[Fraction]]] = None) -> None:
        self.lam: Final[Expr] = lam
        self.roots: Final[list[Expr]] = roots_
        self.p: Final[Expr] = p
        self.q2: Final[Expr] = q2
        self.facts: Final[list[Boolean]] = [] if facts is None else facts
        #: the dummy of the real root of an irreducible numeric cubic with
        #: its minimal polynomial (monic, dense): ``p`` and ``q2`` are
        #: polynomials in it, and the constants of the reduction elements
        #: of its number field
        self.algebraic: Final[Optional[tuple[Symbol, list[Fraction]]]] = algebraic


#: the size (in characters of the printed form, with the algebraic
#: numbers as dummies) beyond which a value in indexed roots is not built:
#: the printed value would run to hundreds of kilobytes
_ROOTOF_SIZE = 2500


def _printed_size(e: Expr) -> int:
    """The length of the printed form of ``e`` with the dummies under the
    names the old module gave them (without the numbers of :func:`_fresh`)."""
    rule: dict[Basic, Basic] = {d: Dummy(d.name.rstrip('0123456789'))
                                for d in e.atoms(Dummy) if isinstance(d, Dummy)}
    return len(str(e.xreplace(rule)))


def _restore(value: Expr, radicals: dict[Symbol, Expr], facts: Sequence[Boolean]) -> Optional[Expr]:
    """The value with the radicals and the dummies of algebraic numbers
    replaced by their expressions; ``None`` for a value in indexed roots
    beyond :data:`_ROOTOF_SIZE`. A value in indexed roots is built
    without evaluation (as the old module built SymPy's ``CRootOf``
    values, whose assumptions on every sum and power cost a minute of
    ``evalf`` per kilobyte and add nothing to a value which is exact as
    it stands)."""
    values, _ = _numeric_values(list(facts))
    rule: dict[Basic, Basic] = {s: v for s, v in radicals.items()}
    if any(v.has(IndexedRoot) for v in values.values()):
        timeout = settings.timeout
        compact = attempt(lambda: radsimp(value), timeout / 8 if timeout else None, native=True)
        if compact is not None and _printed_size(compact) < _printed_size(value):
            value = compact
        if _printed_size(value) > _ROOTOF_SIZE:
            return None
        return _numeric(_expr(value.xreplace(rule)), values, evaluated=False)
    return _numeric(_expr(value._xreplace_evaluated(rule)), values)


def _complex_factors(P: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_ComplexFactors]:
    """The factors of a cubic or a quartic with exactly one pair of
    complex roots, read from the factorisation (a numeric polynomial
    whose quadratic factor is not rational through its roots)."""
    factored = _factor_list(P, x)
    if factored is None:
        return None
    coefficient, factors = factored
    lam = coefficient
    roots_: list[Expr] = []
    quadratic: Optional[tuple[Expr, Expr]] = None
    pair: Optional[tuple[Expr, Expr]] = None
    facts: list[Boolean] = []
    algebraic: Optional[tuple[Symbol, list[Fraction]]] = None
    for factor_, multiplicity in factors:
        if not factor_.has(x):
            lam = lam * factor_**multiplicity
            continue
        if multiplicity != 1:
            return None
        coefficients = _coefficients(factor_, x)
        if coefficients is None:
            return None
        degree = max(coefficients)
        lead = coefficients[degree]
        if degree == 1:
            roots_.append(cancel(-coefficients.get(0, Integer(0)) / lead))
        elif degree == 2 and quadratic is None:
            c1, c0 = coefficients.get(1, Integer(0)) / lead, coefficients.get(0, Integer(0)) / lead
            quadratic = (cancel(c1), cancel(c0))
        elif degree == 3 and quadratic is None and pair is None and not roots_ \
                and not factor_.free_symbols - {x}:
            # an irreducible numeric cubic x**3 + c2 x**2 + c1 x + c0 with
            # one real root r: its quadratic cofactor is
            # x**2 + (c2 + r) x + c1 + r (c2 + r), so that the centre and
            # the height of the conjugate pair are polynomials in r, and
            # every constant of the reduction is an element of QQ(r)
            monic = cancel(factor_ / lead)
            dense = _rational_coefficients(monic, x)
            reals = _real_roots_rational(monic, x)
            if dense is None or reals is None or len(reals) != 1:
                return None
            r = _fresh('r', real=True)
            facts = [Eq(r, reals[0])]
            b = Rational(dense[1].numerator, dense[1].denominator) + r
            p = -b / 2
            pair = (p, expand(Rational(dense[2].numerator, dense[2].denominator) + r * b - p**2))
            roots_.append(r)
            algebraic = (r, dense)
        elif degree in (3, 4) and quadratic is None and pair is None and not roots_ \
                and not factor_.free_symbols - {x}:
            # an irreducible numeric factor: its real roots and the
            # quadratic of its conjugate pair, as dummies with values
            numeric = _numeric_factors(cancel(factor_ / lead), x)
            if numeric is None or len(numeric.pairs) != 1:
                return None
            roots_.extend(numeric.reals)
            pair = numeric.pairs[0]
            facts = numeric.facts
        else:
            return None
        lam = lam * lead
    if quadratic is not None:
        c1, c0 = quadratic
        p = -c1 / 2
        pair = (p, cancel(c0 - p**2))
    if pair is None or len(roots_) not in (1, 2):
        return None
    p, q2 = pair
    if _ask(q2 > 0, _with_facts(assumptions, facts)) is not True:
        return None
    if len(roots_) == 2:
        below = _less(roots_[0], roots_[1], _with_facts(assumptions, facts))
        if below is None:
            return None
        if not below:
            roots_.reverse()
    return _ComplexFactors(cancel(lam), roots_, p, q2, facts, algebraic)


class _CosineMap:
    """The cell mapped onto ``t = cos(theta)`` in ``(-1, 1)``: ``x = X(t)``,
    ``P(X(t)) = lam * X'(t)**2 * (1 - t**2) * (1 - m + m t**2) / g2``
    with ``sigma`` the sign of ``X'`` on the range and ``preimage`` the
    inverse map (``-1`` at the infinite end of a half-line). Symbolic
    radicals ``A = sqrt((a - p)**2 + q**2)`` are positive symbols in
    the map, so that the sign questions are polynomial: the values are
    restored in the result."""

    __slots__ = ('X', 'm', 'g2', 'sigma', 't', '_preimage', '_infinite', 'radicals', 'facts', 'squares')

    def __init__(self, X: Expr, m: Expr, g2: Expr, sigma: Expr, t: Symbol, preimage: Expr,
                 infinite: Optional[Expr], radicals: dict[Symbol, Expr], facts: list[Boolean],
                 squares: dict[Symbol, Expr]) -> None:
        #: the squares of the symbols of the radicals, ``{A: (a - p)**2 + q**2}``
        self.squares: Final[dict[Symbol, Expr]] = squares
        self.X: Final[Expr] = X
        self.m: Final[Expr] = m
        self.g2: Final[Expr] = g2
        self.sigma: Final[Expr] = sigma
        self.t: Final[Symbol] = t
        self._preimage: Final[Expr] = preimage
        self._infinite: Final[Optional[Expr]] = infinite
        #: the symbols standing for the radicals A, B of symbolic
        #: parameters, and what is known about them (the triangle
        #: inequalities of the distances to the complex root)
        self.radicals: Final[dict[Symbol, Expr]] = radicals
        self.facts: Final[list[Boolean]] = facts

    def preimage(self, y: Expr, x: Symbol) -> Expr:
        if y == self._infinite:
            return Integer(-1)
        return cancel(_expr(self._preimage.subs(x, y)))


def _cosine_map(factors: _ComplexFactors, cell: int, t: Symbol, x: Symbol) -> Optional[_CosineMap]:
    """Byrd–Friedman 241 for the cell between the real roots of a quartic
    and 240 for the half-lines of a cubic."""
    p, q2 = factors.p, factors.q2
    radicals: dict[Symbol, Expr] = {}
    facts: list[Boolean] = []
    squares: dict[Symbol, Expr] = {}
    if len(factors.roots) == 2:
        if cell != 1:
            return None
        b, a = factors.roots
        A = _radical((a - p)**2 + q2, radicals, facts, squares)
        B = _radical((b - p)**2 + q2, radicals, facts, squares)
        if radicals:
            # the sides a - b, A, B of the triangle with the complex root
            facts.extend([(a - b)**2 > (A - B)**2, (a - b)**2 < (A + B)**2])
        X = (a * B + b * A - t * (a * B - b * A)) / (A + B + t * (A - B))
        m = cancel(((a - b)**2 - (A - B)**2) / (4 * A * B))
        preimage = (a * B + b * A - x * (A + B)) / (a * B - b * A + x * (A - B))
        return _CosineMap(X, m, 1 / (A * B), Integer(-1), t, preimage, None, radicals, facts, squares)
    a = factors.roots[0]
    A = _radical((a - p)**2 + q2, radicals, facts, squares)
    if radicals:
        facts.append(A**2 > (a - p)**2)
    if cell == 1:
        # (a, oo): x = a + A (1 - t)/(1 + t), decreasing from oo to a
        r = (x - a) / A
        return _CosineMap(a + A * (1 - t) / (1 + t), cancel((A - (a - p)) / (2 * A)), 1 / A,
                          Integer(-1), t, (1 - r) / (1 + r), oo, radicals, facts, squares)
    if cell == -1:
        # (-oo, a): x = a - A (1 - t)/(1 + t), increasing from -oo to a
        r = (a - x) / A
        return _CosineMap(a - A * (1 - t) / (1 + t), cancel((A + (a - p)) / (2 * A)), 1 / A,
                          Integer(1), t, (1 - r) / (1 + r), -oo, radicals, facts, squares)
    return None


def _radical(square: Expr, radicals: dict[Symbol, Expr], facts: list[Boolean],
             squares: Optional[dict[Symbol, Expr]] = None) -> Expr:
    """``sqrt(square)``: a positive symbol recorded in ``radicals`` when
    the square has symbols, its value among the ``facts`` (for the
    numeric decisions of :func:`_ask`) and its square in ``squares``."""
    if not square.free_symbols:
        return sqrt(square)
    symbol = _fresh('A', positive=True)
    radicals[symbol] = sqrt(square)
    facts.append(Eq(symbol, sqrt(square)))
    if squares is not None:
        squares[symbol] = square
        # the polynomial relation, which the decision procedure can use
        # (the value above is only read for the numeric decisions)
        facts.append(Eq(symbol**2, square))
    return symbol


def _parity_parts(G: Expr, t: Symbol, w: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(G_e, G_o)`` with ``G(t) == G_e(t**2) + t G_o(t**2)``."""
    numerator, denominator = cancel(G).as_numer_denom()
    if not numerator.is_polynomial(t) or not denominator.is_polynomial(t):
        return None
    mirrored = _expr(denominator.subs(t, -t))
    numerator = expand(numerator * mirrored)
    denominator = expand(denominator * mirrored)
    even = expand((numerator + _expr(numerator.subs(t, -t))) / 2)
    odd = cancel((numerator - _expr(numerator.subs(t, -t))) / (2 * t))
    parts: list[Expr] = []
    for polynomial in (even, odd, denominator):
        coefficients = _coefficients(polynomial, t)
        if coefficients is None:
            return None
        converted: Expr = Integer(0)
        for k, c in sorted(coefficients.items()):
            if k % 2:
                return None
            converted = converted + c * w**(k // 2)
        parts.append(converted)
    return (cancel(parts[0] / parts[2]), cancel(parts[1] / parts[2]))


def _complex_reduction(R: Expr, P: Expr, e: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions,
                       depth: int, factors: Optional[_ComplexFactors] = None) -> Optional[ConditionalValue]:
    """The integral over a part of a cell of a radicand with two complex
    roots, through the cosine map: the even part of the rational
    prefactor in ``s = 1 - t**2`` is a Legendre form, the odd part is
    elementary in ``s``."""
    if factors is None:
        factors = _complex_factors(P, x, assumptions)
    if factors is None:
        return None
    roots_ = factors.roots
    assumptions = _with_facts(assumptions, factors.facts)
    lo_cell, hi_cell = _position(a, roots_, assumptions), _position(b, roots_, assumptions)
    if lo_cell is None or hi_cell is None:
        return None
    cell = lo_cell if lo_cell % 2 else lo_cell + 1
    if hi_cell not in (cell, cell + 1):
        return None
    if len(roots_) == 2 and cell in (-1, 3):
        numeric = factors if factors.facts else None
        return _inverted_reduction(R, P, e, x, roots_, a, b, cell, assumptions, depth, numeric)
    # the sign of P on the cell: lam (x - r1)(x - r2) q(x) between the
    # roots, lam (x - a) q(x) beyond the root of a cubic
    lam = factors.lam if cell == 2 * len(roots_) - 1 else -factors.lam
    if _ask(lam > 0, assumptions) is not True:
        return None
    # the map, the integrand in its variable and the fields of the
    # constants with what they computed are those of the same integrand
    # reduced before under other relations of its parameter (the cells
    # of the line of a real cube root): the dummies are the same ones
    key: tuple[Expr, ...] = (R, P, e, x, Integer(cell), factors.lam, factors.p, factors.q2, *factors.roots)
    shared = _SHARED.get(key) if not factors.facts else None
    if shared is None:
        variable = _fresh('t')
        mapped = _cosine_map(factors, cell, variable, x)
        if mapped is None:
            return None
        shared = _SharedReduction(variable, _fresh('s', positive=True), mapped)
        if not factors.facts:
            if len(_SHARED) >= _SHARED_SIZE:
                _SHARED.clear()
            _SHARED[key] = shared
    t, mapping = shared.t, shared.mapping
    X, m = mapping.X, mapping.m
    assumptions = _with_facts(assumptions, mapping.facts)
    t0, t1 = mapping.preimage(a, x), mapping.preimage(b, x)
    # P(X)^e = (lam/g2)^e (sigma X')^(2e) ((1 - t^2)(1 - m + m t^2))^e, the
    # rest of the integrand is R(X) X' dt
    # the constant sqrt(lam/g2) stays outside: G is a rational function of
    # t over the field of the roots and of the radicals of the map alone
    Xp = X.diff(t)
    root = sqrt(lam / mapping.g2)
    R_X = _expr(R.subs(x, X))
    if e == -_HALF:
        G = R_X * mapping.sigma
        scale = 1 / root
    else:
        G = R_X * Xp * mapping.sigma * Xp * (1 - t**2) * (1 - m + m * t**2)
        scale = root
    s = shared.s
    ends = [end for end in (t0, t1) if not isinstance(end, (Infinity, NegativeInfinity))]
    value: Optional[Expr] = None
    # the field of the constants: with the relations of the root and of
    # the radicals of the map, and when a computation fails there (the
    # square of a radical is a square in the field), with all of them
    # independent symbols
    for related in (True, False):
        # (the ends of another range of the same integrand give the same
        # field when they bring no constant of their own)
        signature = (related, constant_signature([G, m] + ends, [t, s], mapping.squares if related else None))
        known = shared.fields.get(signature)
        if known is None:
            if related:
                field = constant_field([G, m] + ends, [t, s], mapping.squares, factors.algebraic)
            else:
                field = constant_field([G, m] + ends, [t, s])
            # the poles of G: the images of those of R, and t = -1 (x infinite)
            images: list[Expr] = [Integer(-1), Integer(1)]
            for pole in field.poles_of(R, x) or []:
                image = mapping.preimage(pole, x)
                if image.is_finite is not False:
                    images.append(image)
            shared.fields[signature] = (field, images)
        else:
            field, images = known
        parts = _CosineParts(G, t, s, m, assumptions, field, images, lambda: _regular_on(R, x, a, b, field, assumptions))
        value = parts.between(t0, t1)
        if value is not None or not field.failed or not (mapping.squares or factors.algebraic):
            break
    if value is None:
        return None
    _leave_out_undefined(scale * value, assumptions)
    restored = _restore(scale * _reveal(value), mapping.radicals, factors.facts + mapping.facts)
    return None if restored is None else ConditionalValue(restored)


def _leave_out_undefined(value: Expr, assumptions: Assumptions) -> None:
    """The isolated values of the parameter at which a part of ``value``
    (a denominator, the argument of a logarithm) vanishes or is not
    defined, left out of the value of the call of
    :func:`elliptic_integral` under way; the call is not ``settled`` when
    they are not found for a part."""
    if not _EXCEPTIONAL:
        return
    collector = _EXCEPTIONAL[-1]
    symbols = {symbol for symbol in value.free_symbols if isinstance(symbol, Symbol) and symbol not in _FUNCTION_VALUES}
    if not symbols:
        return
    total: Expr = Integer(0)
    for symbol in symbols:
        total = total + symbol
    interval = _interval_of(total, _numeric_values(assumptions)[1])
    if interval is None:
        collector.settled = False
        return
    parameter, lower, upper, squares = interval
    for part in _undefined_parts(value, symbols):
        points = _zeros_of_part(part, parameter, lower, upper, squares)
        if points is None:
            collector.settled = False
            continue
        for point in points:
            collector.conditions[Ne(parameter, point)] = None


def _zeros_of_part(part: Expr, parameter: Symbol, lower: Optional[Fraction], upper: Optional[Fraction],
                   squares: Sequence[tuple[Symbol, Expr]]) -> Optional[list[Expr]]:
    """The points of the interval at which a ``part`` of a value of the
    reduction vanishes: factor by factor, a square root and an absolute
    value where their arguments do, and a sum ``u + v`` of two products
    of square roots (the numerators of the logarithms) among the zeros
    of ``u**2 - v**2``; ``None`` for another one."""
    found: list[Expr] = []
    for factor_ in Mul.make_args(part):
        while True:
            if isinstance(factor_, Pow) and isinstance(factor_.exp, Rational):
                factor_ = factor_.base
            elif isinstance(factor_, Abs):
                factor_ = _expr(factor_.args[0])
            else:
                break
        if factor_ is not part and isinstance(factor_, Mul):
            points = _zeros_of_part(factor_, parameter, lower, upper, squares)
        elif not factor_.free_symbols:
            points = []
        else:
            points = zeros_on_interval(factor_, parameter, lower, upper, squares)
            if points is None and isinstance(factor_, Add):
                points = _zeros_of_roots(factor_, parameter, lower, upper, squares)
        if points is None:
            return None
        found.extend(point for point in points if point not in found)
    return found


def _zeros_of_roots(e: Add, parameter: Symbol, lower: Optional[Fraction], upper: Optional[Fraction],
                    squares: Sequence[tuple[Symbol, Expr]]) -> Optional[list[Expr]]:
    rational: Expr = Integer(0)
    groups: list[Expr] = []
    for term in Add.make_args(e):
        if any(isinstance(node, Pow) and not isinstance(node.exp, Integer) and node.free_symbols
               for node in term.atoms(Pow)):
            groups.append(term)
        else:
            rational = rational + term
    if rational != 0:
        groups.append(rational)
    if len(groups) != 2:
        return None
    norm = _expr(expand_power_base(groups[0]**2)) - _expr(expand_power_base(groups[1]**2))
    points = zeros_on_interval(norm, parameter, lower, upper, squares)
    if points is None:
        return None
    found: list[Expr] = []
    for point in points:
        rule: dict[Basic, Basic] = {parameter: point}
        for symbol, square in squares:
            rule[symbol] = sqrt(_expr(square._xreplace_evaluated(rule)))
        at = reliable_value(_expr(e._xreplace_evaluated(rule)), 20)
        if at is None or not bool(abs(at) > Float(10)**(-12)):
            found.append(point)
    return found


def _regular_on(R: Expr, x: Symbol, a: Expr, b: Expr, field: Fractions, assumptions: Assumptions) -> bool:
    """Whether the rational function ``R(x)`` has all its poles in the
    ``field`` and none of them in ``[a, b]``."""
    poles = field.every_pole_of(R, x)
    if poles is None:
        return False
    for pole in poles:
        below = not isinstance(a, NegativeInfinity) and _ask(pole < a, assumptions) is True
        if not below and (isinstance(b, Infinity) or _ask(pole > b, assumptions) is not True):
            return False
    return True


class _SharedReduction:
    """What the reduction of an integrand through the cosine map
    computes whatever the relations of its parameters are: the variable
    ``t`` of the map and the map, the variable ``s`` of the parts, and
    the fields of the constants (with the relations of the radicals, and
    without them) with the candidates for the poles of the integrand in
    ``t``; a field keeps its partial fractions and its reductions of the
    multiple poles."""

    __slots__ = ('t', 's', 'mapping', 'fields')

    def __init__(self, t: Symbol, s: Symbol, mapping: _CosineMap) -> None:
        self.t: Final[Symbol] = t
        self.s: Final[Symbol] = s
        self.mapping: Final[_CosineMap] = mapping
        self.fields: Final[dict[tuple[bool, tuple[frozenset[Symbol], tuple[Expr, ...]]],
                                tuple[Fractions, list[Expr]]]] = {}


#: the reductions of :func:`_complex_reduction` by the integrand, its
#: range and the factors of its radicand (a few: the cells of one line)
_SHARED: Final[dict[tuple[Expr, ...], _SharedReduction]] = {}
_SHARED_SIZE: Final = 8


class _CosineParts:
    """``Integral(G(t)/sqrt((1 - t**2)(1 - m + m t**2)), (t, t0, t1))`` for
    ``-1 <= t0 < t1 <= 1`` from the even and the odd part of ``G``,
    ``G(t) = G_e(t**2) + t G_o(t**2)``, in ``s = 1 - t**2``: on a range of
    one sign ``sigma``, with ``u = |t|`` running from ``u0`` to ``u1``,

        sigma (F_e(1 - u0**2) - F_e(1 - u1**2)) + F_o(1 - u0**2) - F_o(1 - u1**2)

    with ``F_e`` the antiderivative of ``G_e(1 - s)/(2 sqrt(s (1 - s)(1 - m s)))``
    and ``F_o`` that of ``G_o(1 - s)/(2 sqrt(s (1 - m s)))``, elementary,
    both from :func:`_from_zero`; a range of both signs is cut at
    ``t = 0``. When ``G`` has a pole at ``t = -1`` (the image of the
    infinite end of a half-line) both parts diverge at ``s = 0`` and
    only their sum is finite at the other end ``t = 1``: the values at
    ``0`` are then the regularised ones, which drop the same
    half-integer powers of ``s`` from both. At the end where ``G``
    itself has the pole the integral diverges.

    A pole of ``G`` at ``tau`` inside the cell is a pole ``s = 1 -
    tau**2`` of both parts, on both sides of ``t = 0``: a range on the
    side of ``-tau`` which holds ``-tau``, where ``G`` is regular, holds
    a pole of each part (the mirror image of the pole of ``G``), and the
    integrals of the parts diverge there while that of ``G`` does not.
    The value is then the sum of the finite parts of the two
    (:func:`_from_zero` with these poles as ``mirrors``), in which the
    singular terms cancel (the bug: ``sqrt(t**3 - a)/(t + 2)**3`` over
    ``(1, oo)`` had no value for ``a < -8``, where the pole ``-2`` lies
    beyond the real root and its image mirrors into the range).

    Where the assumptions do not tell whether the mirror image lies on
    the range, and ``G`` is ``regular`` on it, the finite parts are taken
    in the one form which holds in both cases (the bug: ``sqrt(t**3 + t +
    a)/(t + 3)**3`` over ``(0, oo)`` had no value for ``a < 0``, where
    the image of the pole ``-3`` enters the range ``(0, r)`` of the
    negative radicand for a real root ``1/2 < r < 1`` alone)."""

    __slots__ = ('m', 'assumptions', 's', 'valid', 'Q_e', 'Q_o', 'poles', 'field', 'mirrors', '_sides', '_regular',
                 '_known')

    def __init__(self, G: Expr, t: Symbol, s: Symbol, m: Expr, assumptions: Assumptions, field: Fractions,
                 images: Sequence[Expr], regular: Callable[[], bool]) -> None:
        self._regular: Final[Callable[[], bool]] = regular
        self._known: Optional[bool] = None
        self.m: Final[Expr] = m
        self.assumptions: Final[Assumptions] = assumptions
        self.s: Final[Symbol] = s
        #: the field of the constants, in which the parts of ``G`` and
        #: their partial fractions are computed (``images``: values of
        #: ``t`` among which the poles of ``G`` are)
        self.field: Final[Fractions] = field
        parts = field.cosine_parts(G, t, images)
        self.valid: Final[bool] = parts is not None
        self.Q_e: Final[Expr] = Integer(0) if parts is None else parts.even
        self.Q_o: Final[Expr] = Integer(0) if parts is None else parts.odd
        #: the ends of the cell where G has a pole, and the integral diverges
        self.poles: Final[list[Expr]] = [] if parts is None else parts.poles
        #: the poles ``(1 - tau**2, tau)`` of the parts which ``G`` has
        #: at ``tau`` and not at ``-tau``, and the signs of these ``tau``
        self.mirrors: Final[list[tuple[Expr, Expr]]] = [] if parts is None else parts.mirrors
        self._sides: Final[dict[Expr, Optional[Expr]]] = {}

    def regular(self) -> bool:
        """Whether ``G`` has no pole on the range (asked once, when a
        pole of a part is not placed)."""
        if self._known is None:
            self._known = self._regular()
        return self._known

    def _mirrors(self, sigma: Expr) -> list[Expr]:
        """The poles of the parts which are not poles of ``G`` on the
        side ``sigma`` of ``t = 0``: those of a ``tau`` of the other
        sign."""
        found: list[Expr] = []
        for point, tau in self.mirrors:
            if tau not in self._sides:
                self._sides[tau] = self._sign(tau)
            side = self._sides[tau]
            if side is not None and side != 0 and side == -sigma:
                found.append(point)
        return found

    def between(self, t0: Expr, t1: Expr) -> Optional[Expr]:
        if not self.valid or t0 in self.poles or t1 in self.poles:
            return None
        if {t0, t1} == {Integer(1), Integer(-1)}:
            # the whole cell: twice the complete integral of the even part
            value = self._piece(Integer(0), Integer(1), Integer(1), even_only=True)
            return None if value is None else 2 * t1 * value
        signs = [self._sign(t0), self._sign(t1)]
        first_sign, second_sign = signs
        if first_sign is None or second_sign is None:
            value = self._first_kind(t0, t1)
            return self._one_form(t0, t1) if value is None else value
        if first_sign == 0 or second_sign == 0 or first_sign == second_sign:
            sigma: Expr = Integer(1) if Integer(1) in signs else Integer(-1)
            return self._piece(sigma * t0, sigma * t1, sigma)
        # a range of both signs, cut at t = 0 (a piece which holds a
        # pole of the parts, the mirror image of one of the integrand,
        # is found before the other one is computed)
        if self._blocked(first_sign * t0, Integer(0), first_sign) \
                or self._blocked(Integer(0), second_sign * t1, second_sign):
            return None
        first = self._piece(first_sign * t0, Integer(0), first_sign)
        if first is None:
            return None
        second = self._piece(Integer(0), second_sign * t1, second_sign)
        if second is None:
            return None
        return first + second

    def _blocked(self, u0: Expr, u1: Expr, sigma: Expr) -> bool:
        """Whether :meth:`_piece` has no value on this range for a pole
        of a part which is not known to lie outside it, nor to be the
        mirror image of a pole of ``G`` inside it (what
        :func:`_from_zero` asks of every pole, asked before the work)."""
        s0, s1 = self.field.normal(cancel(1 - u0**2)), self.field.normal(cancel(1 - u1**2))
        if s0 == s1:
            return False
        increasing = _ask(s0 < s1, self.assumptions)
        if increasing is None:
            return True
        lower, upper = (s0, s1) if increasing else (s1, s0)
        mirrors = self._mirrors(sigma)
        for Q in (self.Q_e, self.Q_o):
            if Q == 0:
                continue
            parts = self.field.partial_fractions(Q)
            if parts is None:
                return True
            for alpha, beta, _ in parts.poles:
                if beta != 0 and _ask((alpha * lower + beta) * (alpha * upper + beta) > 0,
                                      self.assumptions) is not True \
                        and not _mirror_inside(alpha, beta, lower, lower, upper, self.assumptions, self.field,
                                               mirrors) and not self.regular():
                    return True
        return False

    def _first_kind(self, t0: Expr, t1: Expr) -> Optional[Expr]:
        """The integral of a constant ``G`` in the one form which holds
        on both sides of ``t = 0``, ``G (F(acos(t0) | m) - F(acos(t1) |
        m))`` with the amplitude in ``(0, pi)`` (Byrd–Friedman 240.00,
        241.00, where ``cos(phi)`` is the image of the end): for the ends
        whose side of ``t = 0`` the assumptions do not settle (a symbolic
        end, a root in a parameter), where the forms in ``s = 1 - t**2``
        need the sign of each (the bug: ``1/sqrt(x**3 - 1)`` over ``(c,
        oo)`` with ``c > 1`` and ``1/sqrt(x**3 - r**3)`` over ``(2, 3)``
        with ``r < 1`` had no value). ``None`` when ``G`` is not a
        constant."""
        if self.Q_o != 0 or self.Q_e.has(self.s):
            return None

        def at(tau: Expr) -> Expr:
            if tau == 1:
                return Integer(0)
            if tau == -1:
                return 2 * _cached(elliptic_k, (self.m,))
            return _cached(elliptic_f, (acos(tau), self.m))

        return 2 * self.Q_e * (at(t0) - at(t1))

    def _one_form(self, t0: Expr, t1: Expr) -> Optional[Expr]:
        """The integral in the one form which holds on both sides of
        ``t = 0``, for the ends whose side the assumptions do not settle
        (the bug: ``t/sqrt((t - r)*(t**2 + r*t + r**2 + 1))`` over ``(0,
        1)`` had no value for ``-1 < r < 0``, the image of the end
        ``1`` changing its sign inside): with ``theta = acos(t)`` in
        ``(0, pi)`` the even part is ``Phi(t0) - Phi(t1)`` for the
        antiderivative ``Phi`` in ``theta`` normalised at ``theta = 0``
        (:class:`_LegendreCosine`; twice the complete integral at ``t =
        -1``), and the odd part is a function of ``s = 1 - t**2`` as it
        is. On the way from ``theta = 0`` the point ``s`` leaves ``0`` and
        may pass through ``1`` and come back: no pole of a part may lie
        in ``(0, 1]`` unless ``G`` is regular on the range (the finite
        parts then, on either side of the pole). At ``s = 0`` there may be
        one, where ``G`` has a pole at the one of ``1`` and ``-1`` which is
        not an end (the bug: ``sqrt(x**3 - r**3)/(x + 1)`` over ``(r, 1)``
        had no value for ``0 < r < 1``)."""
        field = self.field
        regular = self.regular()
        total: Expr = Integer(0)
        for tau, weight in ((t0, 1), (t1, -1)):
            at_end = tau == -1
            if tau == 1:
                # (with a pole of the parts at s = 0, the mirror image of
                # one of G at the other end t = -1, the regularised
                # antiderivatives, odd in theta, whose singular terms
                # cancel: 0 too)
                continue
            point: Expr = Integer(0) if at_end else field.normal(cancel(1 - tau**2))
            if self.Q_e != 0:
                if at_end:
                    complete = _from_zero(self.Q_e, self.s, Integer(1), _Legendre(self.m), self.assumptions,
                                          Integer(0), Integer(1), field, regular=regular)
                    even = None if complete is None else 2 * complete
                else:
                    even = _from_zero(self.Q_e, self.s, point, _LegendreCosine(self.m, tau), self.assumptions,
                                      Integer(0), Integer(1), field, regular=regular)
                if even is None:
                    return None
                total = total + weight * even
            if self.Q_o != 0 and not at_end:
                odd = _from_zero(self.Q_o, self.s, point, _Elementary(self.m), self.assumptions,
                                 Integer(0), Integer(1), field, regular=regular)
                if odd is None:
                    return None
                total = total + weight * odd
        return total

    def _sign(self, tau: Expr) -> Optional[Expr]:
        if tau == 0:
            return Integer(0)
        if _ask(tau > 0, self.assumptions) is True:
            return Integer(1)
        if _ask(tau < 0, self.assumptions) is True:
            return Integer(-1)
        return None

    def _piece(self, u0: Expr, u1: Expr, sigma: Expr, even_only: bool = False) -> Optional[Expr]:
        """The integral over ``t`` from ``sigma u0`` to ``sigma u1``, with
        ``u0, u1`` in ``[0, 1]`` (of the even part alone when asked)."""
        s0, s1 = self.field.normal(cancel(1 - u0**2)), self.field.normal(cancel(1 - u1**2))
        if s0 == s1:
            return Integer(0)
        increasing = _ask(s0 < s1, self.assumptions)
        if increasing is None:
            return None
        lower, upper = (s0, s1) if increasing else (s1, s0)
        total: Expr = Integer(0)
        pieces: tuple[tuple[Expr, _Radical, Expr, bool], ...] = (
            (self.Q_e, _Legendre(self.m), sigma, True), (self.Q_o, _Elementary(self.m), Integer(1), False))
        # (the whole cell holds the poles themselves: no mirror image there)
        mirrors: list[Expr] = [] if even_only else self._mirrors(sigma)
        for Q, radical, weight, legendre in pieces:
            if Q == 0 or (even_only and not legendre):
                continue
            at_s0 = _from_zero(Q, self.s, s0, radical, self.assumptions, lower, upper, self.field, mirrors)
            at_s1 = None if at_s0 is None else _from_zero(Q, self.s, s1, radical, self.assumptions, lower, upper,
                                                          self.field, mirrors)
            if at_s1 is None and not even_only and self.regular():
                at_s0 = _from_zero(Q, self.s, s0, radical, self.assumptions, lower, upper, self.field, mirrors,
                                   regular=True)
                at_s1 = None if at_s0 is None else _from_zero(Q, self.s, s1, radical, self.assumptions, lower, upper,
                                                              self.field, mirrors, regular=True)
            if at_s0 is None or at_s1 is None:
                return None
            total = total + weight * (at_s0 - at_s1)
        return total


# ---------------------------------------------------------------------------
# Four complex roots

class _Numeric:
    """The roots of a numeric polynomial as dummies: the real roots
    (increasing), the pairs ``(p, q**2)`` of the conjugate complex roots
    ``p +- I q``, and the ``facts`` giving their values (indexed roots or
    radicals: the real roots, ``re(r)`` and ``im(r)**2``); the polynomial
    machinery is kept away from the algebraic numbers, whose minimal
    polynomials it would otherwise compute, and the questions are
    decided numerically by :func:`_ask`."""

    __slots__ = ('reals', 'pairs', 'facts')

    def __init__(self, reals: list[Expr], pairs: list[tuple[Expr, Expr]], facts: list[Boolean]) -> None:
        self.reals: Final[list[Expr]] = reals
        self.pairs: Final[list[tuple[Expr, Expr]]] = pairs
        self.facts: Final[list[Boolean]] = facts


#: the working precision (bits) of the numerical roots of a numeric radicand
_PRECISION = 200


def _numeric_factors(P: Expr, x: Symbol) -> Optional[_Numeric]:
    """The roots of the monic numeric polynomial ``P`` (rational
    coefficients, squarefree): the real ones exact, the conjugate pairs
    in the increasing order of their real parts (SymPy's ``all_roots``)
    numerically, their real parts and moduli made exact by
    :func:`_algebraic_parts`."""
    dense = _rational_coefficients(P, x)
    if dense is None:
        return None
    exact_reals = _real_roots_rational(P, x)
    if exact_reals is None:
        return None
    degree = len(dense) - 1
    with working_precision(_PRECISION):
        try:
            numerical = mpmath.polyroots([mpmath.mpf(c.numerator) / c.denominator for c in dense],
                                         maxsteps=200, extraprec=2 * _PRECISION)
        except mpmath.libmp.NoConvergence:
            return None
        upper = sorted((mpmath.mpc(r) for r in numerical if mpmath.im(r) > 0), key=lambda r: float(mpmath.re(r)))
    if len(exact_reals) + 2 * len(upper) != degree:
        return None
    reals: list[Expr] = []
    pairs: list[tuple[Expr, Expr]] = []
    facts: list[Boolean] = []
    for r in exact_reals:
        if isinstance(r, Rational):
            reals.append(r)
            continue
        c = _fresh('r', real=True)
        facts.append(Eq(c, r))
        reals.append(c)
    for z in upper:
        parts = _algebraic_parts(P, x, z)
        if parts is None:
            return None
        real_part, modulus2 = parts
        p, q2 = _fresh('p', real=True), _fresh('q2', positive=True)
        facts.append(Eq(p, real_part))
        facts.append(Eq(q2, modulus2 - real_part**2))
        pairs.append((p, q2))
    return _Numeric(reals, pairs, facts)


def _algebraic_parts(P: Expr, x: Symbol, r: mpmath.mpc) -> Optional[tuple[Expr, Expr]]:
    """``(re(r), |r|**2)`` of a complex root ``r`` of the numeric ``P`` as
    real algebraic numbers of their own minimal polynomials, from the
    resultants whose roots are the half sums ``(r_i + r_j)/2`` and the
    products ``r_i r_j`` of the roots, the right root picked numerically
    at forty digits (the roots of the squarefree resultants are
    distinct); ``None`` when this fails (the old module kept ``re(r)``
    and ``re(r)**2 + im(r)**2`` of a ``CRootOf`` then, which the core has
    not got)."""
    y, z = _fresh('y'), _fresh('z')
    n = _degree(P, x)
    if n is None:
        return None
    P_y = _expr(P.subs(x, y))
    images = (_expr(P.subs(x, 2 * z - y)), expand(y**n * _expr(P.subs(x, z / y))))
    with working_precision(_PRECISION):
        targets = (mpmath.re(r), mpmath.re(r)**2 + mpmath.im(r)**2)
    found: list[Expr] = []
    for image, target in zip(images, targets):
        try:
            combined = resultant(P_y, image, y)
            _, squarefree = sqf_list(combined, z)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            return None
        part: Expr = Integer(1)
        for base, _multiplicity in squarefree:
            part = part * base
        candidates = _real_roots_rational(expand(part), z)
        if not candidates:
            return None
        distances: list[tuple[mpmath.mpf, int]] = []
        for i, c in enumerate(candidates):
            value = numeric_value(c, _PRECISION)
            if value is None:
                return None
            with working_precision(_PRECISION):
                distances.append((abs(value - target), i))
        distances.sort()
        if len(distances) > 1 and distances[1][0] < mpmath.mpf(10)**(-20):
            return None
        if distances[0][0] > mpmath.mpf(10)**(-30):
            return None
        found.append(candidates[distances[0][1]])
    return (found[0], found[1])


class _TwoPairs:
    """``P = lam * ((x - p1)**2 + q1**2) * ((x - p2)**2 + q2**2)``, with
    the values of the dummies of algebraic numbers in ``facts``."""

    __slots__ = ('lam', 'pairs', 'facts')

    def __init__(self, lam: Expr, pairs: list[tuple[Expr, Expr]], facts: list[Boolean]) -> None:
        self.lam: Final[Expr] = lam
        self.pairs: Final[list[tuple[Expr, Expr]]] = pairs
        self.facts: Final[list[Boolean]] = facts


def _two_pairs(P: Expr, x: Symbol, assumptions: Assumptions) -> Optional[_TwoPairs]:
    """A quartic with no real roots as the product of two positive
    definite quadratics (rational ones from the factorisation, numeric
    irrational ones from the conjugate pairs of roots)."""
    factored = _factor_list(P, x)
    if factored is None:
        return None
    coefficient, factors = factored
    lam = coefficient
    pairs: list[tuple[Expr, Expr]] = []
    facts: list[Boolean] = []
    for factor_, multiplicity in factors:
        if not factor_.has(x):
            lam = lam * factor_**multiplicity
            continue
        if multiplicity != 1:
            return None
        coefficients = _coefficients(factor_, x)
        if coefficients is None:
            return None
        degree = max(coefficients)
        lead = coefficients[degree]
        lam = lam * lead
        if degree == 2:
            c1 = cancel(coefficients.get(1, Integer(0)) / lead)
            c0 = cancel(coefficients.get(0, Integer(0)) / lead)
            p = -c1 / 2
            pairs.append((p, cancel(c0 - p**2)))
        elif degree == 4 and not factor_.free_symbols - {x}:
            numeric = _numeric_factors(cancel(factor_ / lead), x)
            if numeric is None or numeric.reals:
                return None
            pairs.extend(numeric.pairs)
            facts.extend(numeric.facts)
        else:
            return None
    if len(pairs) != 2:
        return None
    for _, q2 in pairs:
        if _ask(q2 > 0, _with_facts(assumptions, facts)) is not True:
            return None
    return _TwoPairs(cancel(lam), pairs, facts)


class _TangentMap:
    """The real line mapped onto ``theta`` in ``(-pi/2, pi/2)``: ``x = X(t)``
    with ``t = lambda tan(theta)``, chosen so that
    ``P(X(t)) dt**2 = lam B1 B2 (1 - m sin(theta)**2) X'(t)**2 dt**2 / cos(theta)**4``
    (Byrd–Friedman 267). ``X`` is the bilinear map ``(beta + alpha t)/(1 + t)``
    with the pencil parameters ``alpha > beta`` for which both quadratics
    become ``A_i t**2 + B_i`` (up to ``(1 + t)**2``), or the shift
    ``p + t`` when the quadratics share their centre; ``pole`` is the
    ``x`` sent to ``t = oo`` (``None`` for the shift), ``infinite`` the
    ``t`` of ``x = +-oo``, ``lam_`` the scale ``lambda``."""

    __slots__ = ('X', 'Xp', '_preimage', 'pole', 'infinite', 'lam_', 'm', 'B1B2', 'bilinear', 'radicals', 'facts')

    def __init__(self, X: Expr, Xp: Expr, preimage: Expr, pole: Optional[Expr], infinite: Expr,
                 lam_: Expr, m: Expr, B1B2: Expr, bilinear: bool, radicals: dict[Symbol, Expr],
                 facts: list[Boolean]) -> None:
        self.X: Final[Expr] = X
        self.Xp: Final[Expr] = Xp
        self._preimage: Final[Expr] = preimage
        self.pole: Final[Optional[Expr]] = pole
        self.infinite: Final[Expr] = infinite
        self.lam_: Final[Expr] = lam_
        self.m: Final[Expr] = m
        self.B1B2: Final[Expr] = B1B2
        self.bilinear: Final[bool] = bilinear
        self.radicals: Final[dict[Symbol, Expr]] = radicals
        self.facts: Final[list[Boolean]] = facts

    def preimage(self, y: Expr, x: Symbol) -> Expr:
        if isinstance(y, (Infinity, NegativeInfinity)):
            return self.infinite if self.bilinear else y
        return cancel(_expr(self._preimage.subs(x, y)))


def _named(value: Expr, facts: list[Boolean], numeric: bool) -> Expr:
    """``value`` itself, or with ``numeric`` a positive dummy standing for
    it with its value among the facts: the algebraic numbers of a numeric
    radicand are decided numerically anyway, and the named quantities keep
    the result compact."""
    if not numeric or not value.free_symbols:
        return value
    symbol = _fresh('c', positive=True)
    facts.append(Eq(symbol, value))
    return symbol


def _tangent_map(pairs: list[tuple[Expr, Expr]], t: Symbol, x: Symbol,
                 assumptions: Assumptions, numeric: bool = False) -> Optional[_TangentMap]:
    (p1, q1), (p2, q2) = pairs
    radicals: dict[Symbol, Expr] = {}
    facts: list[Boolean] = []
    A: list[Expr]
    B: list[Expr]
    pole: Optional[Expr]
    if cancel(p1 - p2) == 0:
        # (t**2 + q1**2)(t**2 + q2**2): A_i = 1, B_i = q_i**2
        X = p1 + t
        A = [Integer(1), Integer(1)]
        B = [q1, q2]
        preimage = x - p1
        Xp: Expr = Integer(1)
        pole = None
        infinite: Expr = oo
        bilinear = False
    else:
        # (beta - p_i)(alpha - p_i) = -q_i**2: alpha + beta = u, alpha beta = v
        c1, c2 = p1**2 + q1, p2**2 + q2
        u = cancel((c1 - c2) / (p1 - p2))
        v = cancel(p1 * u - c1)
        d = _radical(cancel(u**2 - 4 * v), radicals, facts)
        if radicals:
            facts.append(d**2 > (u - 2 * p1)**2)
        alpha, beta = (u + d) / 2, (u - d) / 2
        if numeric:
            # alpha > beta named, alpha - beta = d kept
            alpha_, beta_ = _fresh('alpha', real=True), _fresh('beta', real=True)
            facts.extend([Eq(alpha_, alpha), Eq(beta_, beta)])
            alpha, beta = alpha_, beta_
        X = (beta + alpha * t) / (1 + t)
        A = [_named((alpha - p1)**2 + q1, facts, numeric), _named((alpha - p2)**2 + q2, facts, numeric)]
        B = [_named((beta - p1)**2 + q1, facts, numeric), _named((beta - p2)**2 + q2, facts, numeric)]
        preimage = (x - beta) / (alpha - x)
        Xp = (alpha - beta) / (1 + t)**2
        pole = alpha
        infinite = Integer(-1)
        bilinear = True
    assumptions = _with_facts(assumptions, facts)
    # labels with A2 B1 < A1 B2, so that 0 < m < 1
    ordered = _ask(A[1] * B[0] < A[0] * B[1], assumptions)
    if ordered is None:
        return None
    if not ordered:
        A.reverse()
        B.reverse()
        if _ask(A[1] * B[0] < A[0] * B[1], assumptions) is not True:
            return None
    # the radicals as positive symbols, so that the rational prefactors
    # stay rational functions of symbols
    lam_ = _radical(cancel(B[0] / A[0]), radicals, facts)
    m = cancel(1 - A[1] * B[0] / (A[0] * B[1]))
    return _TangentMap(X, Xp, preimage, pole, infinite, lam_, m, B[0] * B[1], bilinear, radicals, facts)


def _two_pairs_reduction(R: Expr, P: Expr, e: Expr, x: Symbol, a: Expr, b: Expr,
                         assumptions: Assumptions) -> Optional[ConditionalValue]:
    """The integral over a range of the real line of a radicand with two
    pairs of complex roots (positive everywhere), through the tangent
    map: with ``s = sin(theta)**2`` the even part of the rational
    prefactor in ``t`` is a Legendre form and the odd part is a rational
    function times ``1/sqrt(1 - m s)``, elementary. The range is cut at
    the pole of the bilinear map (``theta = +-pi/2``)."""
    factors = _two_pairs(P, x, assumptions)
    if factors is None:
        return None
    assumptions = _with_facts(assumptions, factors.facts)
    if _ask(factors.lam > 0, assumptions) is not True:
        return None
    if _ask(a < b, assumptions) is not True:
        return None
    t = _fresh('t')
    mapping = _tangent_map(factors.pairs, t, x, assumptions, bool(factors.facts))
    if mapping is None:
        return None
    assumptions = _with_facts(assumptions, mapping.facts)
    pieces: list[tuple[Expr, Expr]] = [(a, b)]
    pole = mapping.pole
    if pole is not None:
        inside = _position_of(pole, a, b, assumptions)
        if inside is None:
            return None
        if inside:
            pieces = [(a, pole), (pole, b)]
    lam_, m = mapping.lam_, mapping.m
    root = _radical(cancel(factors.lam * mapping.B1B2), mapping.radicals, mapping.facts)
    assumptions = _with_facts(assumptions, mapping.facts)
    # P(X)^e = lam^e (B1 B2)^e (1 - m s)^e (1 - s)^(-2e) (1 + t)^(-4e), dt = lam_ ds/(2 (1 - s) sqrt(s (1 - s)))
    G = _expr(R.subs(x, mapping.X)) * mapping.Xp
    if mapping.bilinear:
        G = G * ((1 + t)**2)**(-2 * e)
    G = cancel(G)
    if not G.is_rational_function(t):
        return None
    w = _fresh('w', positive=True)
    parts = _parity_parts(G, t, w)
    if parts is None:
        return None
    s = _fresh('s', positive=True)
    G_e = _expr(parts[0].subs(w, lam_**2 * s / (1 - s)))
    G_o = _expr(parts[1].subs(w, lam_**2 * s / (1 - s)))
    if e == -_HALF:
        C0 = lam_ / root
        Q = cancel(C0 * G_e / 2)
        H = cancel(C0 * lam_ * G_o / (2 * (1 - s)))
    else:
        C0 = lam_ * root
        Q = cancel(C0 * G_e * (1 - m * s) / (2 * (1 - s)**2))
        H = cancel(C0 * lam_ * G_o * (1 - m * s) / (2 * (1 - s)**3))
    parts_ = _TangentParts(Q, H, s, m, lam_, assumptions, constant_field([Q, m, lam_], [s]))
    total: Expr = Integer(0)
    for lo, hi in pieces:
        t0: Expr = -oo if lo == pole else mapping.preimage(lo, x)
        t1: Expr = oo if hi == pole else mapping.preimage(hi, x)
        value = parts_.between(t0, t1)
        if value is None:
            return None
        total = total + value
    restored = _restore(_reveal(total), mapping.radicals, factors.facts + mapping.facts)
    return None if restored is None else ConditionalValue(restored)


def _position_of(point: Expr, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[bool]:
    """Whether ``point`` lies strictly inside ``(a, b)``; ``None`` when
    undecided."""
    below: Optional[bool]
    above: Optional[bool]
    if isinstance(a, NegativeInfinity):
        below = True
    else:
        below = _ask(a < point, assumptions)
        if below is None and _ask(a >= point, assumptions) is True:
            below = False
    if isinstance(b, Infinity):
        above = True
    else:
        above = _ask(point < b, assumptions)
        if above is None and _ask(point >= b, assumptions) is True:
            above = False
    if below is None or above is None:
        return None
    return below and above


class _TangentParts:
    """``Integral((Q(s) + odd) ..., theta)`` over ``t`` from ``t0`` to ``t1``
    (``t = lambda tan(theta)``, ``s = sin(theta)**2 = t**2/(lambda**2 + t**2)``):
    on a range of one sign ``sigma``, with ``u = |t|`` from ``u0`` to ``u1``,

        sigma (F_e(s1) - F_e(s0)) + F_o(s1) - F_o(s0)

    with ``F_e`` the antiderivative of ``Q(s)/sqrt(s (1 - s)(1 - m s))``
    (Legendre, from :func:`_from_zero`) and ``F_o`` that of
    ``H(s)/sqrt(1 - m s)``, elementary through ``v = sqrt(1 - m s)``; a
    range of both signs is cut at ``t = 0``."""

    __slots__ = ('Q', 'H', 's', 'm', 'lam_', 'assumptions', 'field')

    def __init__(self, Q: Expr, H: Expr, s: Symbol, m: Expr, lam_: Expr, assumptions: Assumptions,
                 field: Fractions) -> None:
        self.field: Final[Fractions] = field
        self.Q: Final[Expr] = Q
        self.H: Final[Expr] = H
        self.s: Final[Symbol] = s
        self.m: Final[Expr] = m
        self.lam_: Final[Expr] = lam_
        self.assumptions: Final[Assumptions] = assumptions

    def between(self, t0: Expr, t1: Expr) -> Optional[Expr]:
        signs = [self._sign(t0), self._sign(t1)]
        first_sign, second_sign = signs
        if first_sign is None or second_sign is None:
            return None
        if first_sign == 0 or second_sign == 0 or first_sign == second_sign:
            sigma: Expr = Integer(1) if Integer(1) in signs else Integer(-1)
            return self._piece(sigma * t0, sigma * t1, sigma)
        first = self._piece(first_sign * t0, Integer(0), first_sign)
        second = self._piece(Integer(0), second_sign * t1, second_sign)
        if first is None or second is None:
            return None
        return first + second

    def _sign(self, tau: Expr) -> Optional[Expr]:
        if tau == 0:
            return Integer(0)
        if isinstance(tau, Infinity):
            return Integer(1)
        if isinstance(tau, NegativeInfinity):
            return Integer(-1)
        if _ask(tau > 0, self.assumptions) is True:
            return Integer(1)
        if _ask(tau < 0, self.assumptions) is True:
            return Integer(-1)
        return None

    def _s(self, u: Expr) -> Expr:
        if isinstance(u, Infinity):
            return Integer(1)
        return cancel(u**2 / (self.lam_**2 + u**2))

    def _piece(self, u0: Expr, u1: Expr, sigma: Expr) -> Optional[Expr]:
        s0, s1 = self._s(u0), self._s(u1)
        if s0 == s1:
            return Integer(0)
        increasing = _ask(s0 < s1, self.assumptions)
        if increasing is None:
            return None
        lower, upper = (s0, s1) if increasing else (s1, s0)
        total: Expr = Integer(0)
        if self.Q != 0:
            at_s0 = _from_zero(self.Q, self.s, s0, _Legendre(self.m), self.assumptions, lower, upper, self.field)
            at_s1 = _from_zero(self.Q, self.s, s1, _Legendre(self.m), self.assumptions, lower, upper, self.field)
            if at_s0 is None or at_s1 is None:
                return None
            total = total + sigma * (at_s1 - at_s0)
        if self.H != 0:
            if not _poles_outside(self.H, self.s, lower, upper, self.assumptions):
                return None
            F = _odd_antiderivative(self.H, self.s, self.m)
            if F is None:
                return None
            total = total + _expr(F.subs(self.s, s1)) - _expr(F.subs(self.s, s0))
        return total


def _poles_outside(H: Expr, s: Symbol, lower: Expr, upper: Expr, assumptions: Assumptions) -> bool:
    """Whether no pole of the rational function ``H`` lies on the closed
    range (``False`` when undecided)."""
    _, denominator = cancel(H).as_numer_denom()
    if not denominator.has(s):
        return True
    factored = _factor_list(denominator, s)
    if factored is None:
        return False
    for factor_, _multiplicity in factored[1]:
        if not factor_.has(s):
            continue
        degree = _degree(factor_, s)
        if degree is None:
            return False
        candidates: Optional[list[Expr]]
        if degree <= 2:
            candidates = _low_degree_roots(factor_, s)
        else:
            # SymPy's real_roots over ZZ and QQ
            candidates = _real_roots_rational(factor_, s)
        if candidates is None:
            return False
        for p in candidates:
            if p.is_extended_real is False:
                continue
            if p.is_extended_real is None and _ask(Eq(im(p), 0), assumptions) is False:
                continue
            if _ask((p - lower) * (p - upper) > 0, assumptions) is not True:
                return False
    return True


def _odd_antiderivative(H: Expr, s: Symbol, m: Expr) -> Optional[Expr]:
    """An antiderivative of ``H(s)/sqrt(1 - m s)``: with ``v = sqrt(1 - m s)``
    the integrand is the rational function ``-2 H((1 - v**2)/m)/m`` of
    ``v``, integrated exactly by the native ``ratint``."""
    from .risch.rationaltools import ratint
    v = _fresh('v', positive=True)
    rational = cancel(-2 * _expr(H.subs(s, (1 - v**2) / m)) / m)
    if not rational.is_rational_function(v):
        return None
    F = attempt(lambda: ratint(rational, v), _budget(), native=True)
    if F is None:
        return None
    return _expr(F.subs(v, sqrt(1 - m * s)))


def _at_arcsine(f: Expr, x: Symbol, s: Symbol) -> Expr:
    """``f`` at ``x = asin(sqrt(s))``: the trigonometric functions of ``x``
    written in ``s`` first (``sin(asin(y))`` is not evaluated by the
    core's ``sin``, which SymPy's is), then the other occurrences of
    ``x``."""
    root, co_root = sqrt(s), sqrt(1 - s)
    rule: dict[Basic, Basic] = {Sin(x): root, Cos(x): co_root, Tan(x): root / co_root, Cot(x): co_root / root,
                                Sec(x): 1 / co_root, Csc(x): 1 / root}
    return _expr(_expr(f._xreplace_evaluated(rule)).subs(x, asin(root)))


def _trigonometric(f: Expr, x: Symbol, a: Expr, b: Expr, assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``Q(sin(x)**2) (1 - m sin(x)**2)**(+-1/2)`` over ``(0, phi)`` through
    ``s = sin(x)**2``; a function of ``cos(x)`` alone over ``(0, phi)``
    with ``phi <= pi`` at the half angle, ``cos(x) = 1 - 2*sin(x/2)**2``
    (``1/sqrt(a - cos(x))`` over ``(0, pi)`` is ``2*K(-2/(a - 1))/sqrt(a
    - 1)`` for ``a > 1``)."""
    found = _trigonometric_squares(f, x, a, b, assumptions)
    if found is not None:
        return found
    cosine = Cos(x)
    if a == 0 and f.has(cosine) and _ask(b > 0, assumptions) is True and _ask(b <= pi, assumptions) is True:
        u = _fresh('u', real=True)
        rule: dict[Basic, Basic] = {cosine: 1 - 2 * Sin(u)**2}
        g = _expr(f._xreplace_evaluated(rule))
        if not g.has(x):
            found = _trigonometric_squares(2 * g, u, a, b / 2, assumptions)
    if found is not None and found.condition is true:
        return found
    algebraic = cosine_substitution(f, x, a, b, assumptions)
    if algebraic is None:
        return found
    h, v, lower, upper = algebraic
    value = _reduce(h, v, lower, upper, assumptions, 0)
    if value is None:
        value = _by_signs(h, v, lower, upper, assumptions)
    return found if value is None else value


def cosine_substitution(f: Expr, x: Symbol, a: Expr, b: Expr,
                        assumptions: Assumptions = None) -> Optional[tuple[Expr, Symbol, Expr, Expr]]:
    """``(h, u, lower, upper)`` with ``Integral(f, (x, a, b)) ==
    Integral(h, (u, lower, upper))`` for a function ``f`` of ``cos(x)``
    alone over a range with ``0 <= a < b <= pi``, on which ``u = cos(x)``
    decreases from ``cos(a)`` to ``cos(b)`` and ``dx = -du/sqrt(1 -
    u**2)``: ``h = f(u)/sqrt(1 - u**2)``, algebraic when ``f`` is. The
    radicand of ``f`` is not asked to be positive: ``1/sqrt(a - cos(x))``
    over ``(0, pi)`` becomes ``1/(sqrt(a - u)*sqrt(1 - u**2))`` over
    ``(-1, 1)``, whose cases in ``a`` are those of the position of ``a``
    against the range. ``None`` when ``f`` is another function of ``x``
    or the range is not known to lie in ``[0, pi]``.

    >>> from sympy_extras.core import symbols, sqrt, pi
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.integrals.elliptic import cosine_substitution
    >>> x, a = symbols('x a')
    >>> h, u, lower, upper = cosine_substitution(1/sqrt(a - cos(x)), x, 0, pi/3)
    >>> h.subs(u, x), lower, upper
    (1/(sqrt(1 - x**2)*sqrt(a - x)), 1/2, 1)
    """
    a_, b_ = to_expr(a), to_expr(b)
    cosine = Cos(x)
    if not f.has(cosine) or a_.has(x) or b_.has(x):
        return None
    if a_ != 0 and _ask(a_ >= 0, assumptions) is not True:
        return None
    if b_ != pi and _ask(b_ <= pi, assumptions) is not True:
        return None
    if _ask(a_ < b_, assumptions) is not True:
        return None
    u = _fresh('u', real=True)
    replaced: dict[Basic, Basic] = {cosine: u}
    g = _expr(f.xreplace(replaced))
    if g.has(x):
        return None
    return (g / sqrt(1 - u**2), u, cos(b_), cos(a_))


def _without_one_minus_square(base: Expr, x: Symbol) -> tuple[Expr, int]:
    """``(B, k)`` with ``base == (1 - x**2)**k * B``, ``k`` as large as it
    goes, ``B`` a polynomial in ``x``."""
    k = 0
    one_minus_square = 1 - x**2
    while True:
        quotient = cancel(base / one_minus_square)
        if not quotient.is_polynomial(x):
            return base, k
        base, k = quotient, k + 1


def sine_substitution(f: Expr, x: Symbol, a: Expr, b: Expr,
                      assumptions: Assumptions = None) -> Optional[ConditionalValue]:
    """``Integral(f, (x, 0, b))`` with ``0 < b <= 1`` for an integrand with
    the square root of ``1 - x**2`` in it, by ``x = sin(theta)``: the
    Legendre normal forms ``R(x**2) (1 - m x**2)**(+-1/2) / sqrt(1 - x**2)``
    become ``Q(sin(theta)**2) (1 - m sin(theta)**2)**(+-1/2)`` over ``(0,
    asin(b))``, read by the trigonometric route, which needs no order of
    the roots of the radicand: the modulus ``m`` may be any expression
    (the bug: with a plain ``t`` the integral of ``sqrt(1 -
    t**2*x**2)/sqrt(1 - x**2)`` over ``(0, 1)`` had the value
    ``elliptic_e(t**2)`` under ``|arg(-t**2)| < pi``, the condition of the
    G-function of ``(1 - t**2 x**2)**(1/2)``, which shuts out every real
    ``t``). A square root of a product with the factor ``1 - x**2`` is
    split, ``sqrt((1 - x**2) B) = sqrt(1 - x**2) sqrt(B)``, which holds on
    the range, where ``1 - x**2 > 0``, and ``sqrt(1 - x**2)`` is
    ``cos(theta) > 0``. The value of the complete integrals,
    ``elliptic_k(m)``, ``elliptic_e(m)`` and ``elliptic_pi(n, m)``, holds
    for every complex ``m``: both sides are analytic in ``m`` off the ray
    ``m >= 1`` and agree for ``0 < m < 1``, and on the ray the principal
    square root of the integrand is the limit from ``Im m < 0``, the side
    of the values of the functions there (mpmath's ``ellipk``,
    ``ellipe``, ``ellippi``). ``None`` when the integrand is not of this
    form or the trigonometric route has no value.

    Examples
    ========

    >>> from sympy_extras.core import symbols, sqrt, Integer
    >>> from sympy_extras.integrals.elliptic import sine_substitution
    >>> x, t = symbols('x t')
    >>> sine_substitution(sqrt(1 - t**2*x**2)/sqrt(1 - x**2), x, Integer(0), Integer(1))
    ConditionalValue(elliptic_e(t**2))
    >>> sine_substitution(1/sqrt((1 - x**2)*(1 - t*x**2)), x, Integer(0), Integer(1))
    ConditionalValue(elliptic_k(t))
    """
    if a != 0 or b.has(x) or not f.has(x):
        return None
    if b != 1 and (_ask(b > 0, assumptions) is not True or _ask(b <= 1, assumptions) is not True):
        return None
    theta = _fresh('theta', real=True)
    sine = sin(theta)
    # (the exponent of 1 - x**2, of cos(theta)**2 after the substitution)
    exponent: Expr = Integer(0)
    rest: list[Expr] = []
    for factor_ in Mul.make_args(f):
        if isinstance(factor_, Pow) and isinstance(factor_.exp, Rational) and factor_.exp.q == 2 \
                and factor_.base.has(x):
            base = factor_.base
            if not base.is_polynomial(x):
                return None
            remaining, k = _without_one_minus_square(base, x)
            exponent = exponent + k * factor_.exp
            if remaining.has(x):
                rest.append(pow(remaining.subs(x, sine), factor_.exp))
            elif remaining != 1:
                # (a constant left: the square root of a negative number
                # splits only for a positive one, and the trigonometric
                # route reads its constants itself)
                return None
        elif factor_.has(x):
            if not factor_.is_rational_function(x):
                return None
            rest.append(factor_.subs(x, sine))
        else:
            rest.append(factor_)
    if exponent == 0:
        return None
    # dx = cos(theta) dtheta and (1 - x**2)**exponent = cos(theta)**(2*exponent)
    power = 2 * exponent + 1
    if not isinstance(power, Integer) or power.p % 2:
        return None
    integrand = mul(*rest, pow(1 - sine**2, Integer(power.p // 2)))
    upper = pi / 2 if b == 1 else asin(b)
    return _trigonometric_squares(integrand, theta, Integer(0), upper, assumptions)


def _trigonometric_squares(f: Expr, x: Symbol, a: Expr, b: Expr,
                           assumptions: Assumptions) -> Optional[ConditionalValue]:
    """``Q(sin(x)**2) (1 - m sin(x)**2)**(+-1/2)`` over ``(0, phi)`` with
    ``phi <= pi/2``. When the sign of the constant term ``alpha`` of the
    radicand ``alpha*(1 - m*s)`` is not known and its symbols are real,
    the value holds under the condition ``alpha > 0``."""
    if a != 0 or _ask(b > 0, assumptions) is not True or _ask(b <= pi / 2, assumptions) is not True:
        return None
    s = _fresh('s', positive=True)
    h = _at_arcsine(f, x, s) / 2
    radical: Optional[Expr] = None
    exponent: Optional[Expr] = None
    for node in h.atoms(Pow):
        if not isinstance(node, Pow):
            continue
        if node.exp in (_HALF, -_HALF) and node.has(s):
            base = node.base
            if radical is not None or not base.is_polynomial(s) or _degree(base, s) != 1:
                return None
            radical, exponent = base, node.exp
    if radical is None or exponent is None:
        return None
    alpha = _expr(radical.subs(s, 0))
    condition: Boolean = true
    positive = _ask(alpha > 0, assumptions)
    if positive is not True:
        if positive is False or not alpha.free_symbols \
                or any(symbol.is_extended_real is not True for symbol in alpha.free_symbols):
            return None
        condition = to_boolean(alpha > 0)
        assumptions = _with_facts(assumptions, [condition])
    m = cancel(-(radical - alpha) / (alpha * s))
    if m.has(s):
        return None
    Q = cancel(h / radical**exponent)
    if not Q.is_rational_function(s):
        return None
    if exponent == -_HALF:
        Q = Q / sqrt(alpha)
    else:
        Q = Q * sqrt(alpha) * (1 - m * s)
    upper: Expr = Integer(1) if b == pi / 2 else sin(b)**2
    value = legendre_reduction(Reduction(Q, m, s, Integer(0), upper), assumptions)
    return None if value is None else ConditionalValue(value, condition)
