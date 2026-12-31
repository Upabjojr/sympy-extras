"""Definite integrals by Meijer G-functions over finite ranges, and of
arguments which are not monomials.

The front end of :func:`.meijerint.meijerint_definite`, whose theorems
integrate over `(0, \\infty)`. This module adds:

1. **The integral over** `(0, B)` **of one G-function** (the incomplete
   Mellin transform, [P]_ section 2.24.2):

   .. math::

       \\int_0^B x^{\\alpha - 1} G^{m,n}_{p,q}\\left(\\eta x \\,\\middle|\\,
       {a_p \\atop b_q}\\right) dx = B^\\alpha G^{m,n+1}_{p+1,q+1}\\left(
       \\eta B \\,\\middle|\\, {1 - \\alpha, a_p \\atop b_q, -\\alpha}\\right),

   the Mellin–Barnes integral of `G` integrated under the integral sign
   (`x^{\\alpha - 1 + s}` gives `B^{\\alpha + s}\\Gamma(\\alpha + s)/
   \\Gamma(\\alpha + s + 1)`). The exchange holds when the integral
   converges at 0, `\\operatorname{Re}(\\alpha + b_j) > 0` for `j \\le m`
   [L]_ (section 5.6), and the contour integral converges uniformly on the
   segment `(0, \\eta B]`: for `p < q` always (the loop around the poles
   of `\\Gamma(b_j - s)`, `G` is entire on the Riemann surface of the
   logarithm); for `p = q` inside the unit disc, `|\\eta| B < 1`, and in
   the sector `|\\arg \\eta| < c^* \\pi`, `c^* = m + n - p > 0`, where the
   integral along a vertical line converges and has no singular point.
   On the edge of the sector lies the singular point `|z| = 1`, `\\arg z
   \\equiv (p - m - n)\\pi \\pmod{2\\pi}` ([D]_ 16.21), where `G` behaves as
   `(1 - |z|)^{\\sigma}`, `\\sigma = \\sum a - \\sum b - 1` (the exponent
   of the hypergeometric series of its residues at 1, [D]_ 16.2(iii)): the
   segment may end there when `\\operatorname{Re}\\,\\sigma > -1`, the value
   being the limit along it. For `c^* \\le 0` the function is defined
   apart inside and outside the unit circle, by series which do not
   continue each other: only `|\\eta| B < 1` is taken. These conditions
   are sufficient, not necessary (the singular point is not always one:
   ``log(x)/(x - 1)``). The functions with `p > q` are left to the
   Heaviside form of :mod:`.meijerint` (they are those of `1/x`, whose
   integral over `(1/B, \\infty)` needs the conditions at infinity).
   A power `x^b` in the argument is the substitution `t = x^b`, a negative
   `b` a flip of the G-function first: no exponent has to be rational.
   The Heaviside forms of the table (``(1 - x**2)**a*Heaviside(1 - x)``,
   also after `t = x^b`) are tried first: their integral over
   `(0, \\infty)` is a quotient of gamma functions, quicker than a
   G-function at its singular point.

   This is what the Heaviside form `G(\\eta x) H(B - x)` of the product
   theorem misses: ``elliptic_k(x**2)*x`` over `(0, 1)` is `1`, the
   singular point of `K` at the end, where the conditions of the product
   theorem (`|\\arg \\sigma| < c^* \\pi`) fail.

2. **Finite ranges and half lines**, split at the points where the
   arguments vanish (:func:`.meijerint._find_splitting_points`, and 0) and
   brought to pieces `(0, d)` by the translations and reflections
   `x = c \\pm u` (:func:`finite_integral`), the half line `(c, \\infty)`
   also by the inversion `x = c + 1/u`, which keeps monomial arguments
   monomial, and as the sum of `(c', \\infty)` and `(c, c')`
   (:func:`half_line_integral`).

3. **Substitutions** which make the arguments monomials
   (:func:`substitutions`): `u = (x - x_0)^2 + d` for an argument with a
   quadratic polynomial (``besselj(0, sqrt(x**2 + 1))``,
   ``exp(-sqrt(x**2 + a))``), `u = 1/(x - x_1)` for a linear fractional
   argument (``exp(-a*x/(1 + x))``), `u = e^{-kx}` for exponentials and
   hyperbolic functions (``1/cosh(x)``, ``exp(x - exp(x))``), each with its
   Jacobian, on the range it maps the original one to (split where the
   map is not monotonic).

4. **Cases of the parameters** (:func:`isolated_value_cases`,
   :func:`sign_cases`, applied by :func:`.meijerint.meijerint_definite` to
   its answer): the isolated values where the condition fails (its
   inequations ``Ne(lhs, rhs)``) or the value keeps an unevaluated
   G-function of a positive argument `z` (the case `|z| = 1` between the
   expansions for `|z| < 1` and `|z| > 1`) are integrated at the point and
   put first, ``Eq(a, b)``; a real parameter `r` for which the condition
   holds on one side of 0 only gets the value at `r = 0` and that of the
   other side, computed with `r = -t`, `t > 0`. A case whose integral
   is not found (it diverges there, as ``exp(-r*x**2)`` at `r \\le 0`)
   is left out, with the condition saying where the value holds.

The values are checked in the tests against quadrature with mpmath at
several values of the parameters.

Examples
========

>>> from sympy_extras.core import Symbol, Integer, oo
>>> from sympy_extras.functions import elliptic_k, cosh, exp
>>> from sympy_extras.integrals.meijerint import meijerint_definite
>>> x = Symbol('x')
>>> meijerint_definite(elliptic_k(x**2)*x, x, Integer(0), Integer(1))
(1, True)
>>> meijerint_definite(1/cosh(x), x, -oo, oo)
(pi, True)

References
==========

.. [P] A. P. Prudnikov, Yu. A. Brychkov, O. I. Marichev, *Integrals and
   series*, vol. 3: More special functions, Gordon and Breach, 1990.
.. [L] Y. L. Luke, *The special functions and their approximations*,
   volume 1, Academic Press, 1969.
.. [D] NIST Digital Library of Mathematical Functions, https://dlmf.nist.gov,
   sections 16.2 and 16.21.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand, expand_mul
from sympy_extras.core.logic import Boolean, and_, false, or_, to_boolean, true
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, oo, pi
from sympy_extras.core.power import Pow, sqrt
from sympy_extras.core.relational import Eq, Ne, eq, gt, lt
from sympy_extras.core.sorting import SortKey, default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import abs_, re, unbranched_argument, unpolarify
from sympy_extras.functions.elementary.exponential import Exp, exp, log
from sympy_extras.functions.elementary.hyperbolic import Cosh, Coth, Csch, Sech, Sinh, Tanh
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.delta_functions import Heaviside, heaviside
from sympy_extras.functions.special.hyper import MeijerG
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import settings
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.powsimp import powdenest
from sympy_extras.simplify.sqrtdenest import sqrtdenest

from .conditions import lower_parameters_defined
from .meijerint import (ConditionalExpr, _CoeffExpValueError, _dummy, _expr, _flip_g, _g, _get_coeff_exp,
                        _guess_expansion, _has, _is_false, _meijerint_definite_2, _meijerint_definite_4,
                        _my_unpolarify, _my_unpolarify_cond, _rewrite1, _rewrite_hyperbolics_as_exp, _split_mul)

__all__ = ['integral_up_to', 'finite_integral', 'half_line_integral', 'substitutions', 'Substitution',
           'monomial_arguments', 'isolated_value_cases', 'sign_cases']

ZERO = Integer(0)
ONE = Integer(1)


@dataclass(frozen=True)
class Substitution:
    """A piece of an integral after a change of variable: the integral of
    ``integrand`` in ``variable`` over ``(lower, upper)``."""
    integrand: Expr
    variable: Symbol
    lower: Expr
    upper: Expr


#: the pieces of one change of variable, whose integrals add up to the
#: integral sought, and the name of the substitution
Change = tuple[str, list[Substitution]]


# ---------------------------------------------------------------------------
# the integral of one G-function over (0, B)

def _regular_on_the_segment(g: MeijerG, eta: Expr, end: Expr) -> Boolean:
    """The condition that the G-function ``g`` (``p = q``) of the argument
    ``eta*t`` is the analytic function of the integrand for ``t`` in ``(0,
    end)``, integrable at ``end``: inside the unit disc; or in the sector
    ``|arg z| < c*pi`` (``c = m + n - p > 0``), where its Mellin–Barnes
    integral converges and it has no singular point; or on the edge of the
    sector, which holds the singular point ``|z| = 1``, ``arg z = (p - m -
    n)*pi`` (mod ``2*pi``), up to that point when the integrand is
    integrable there (the exponent ``sum(a) - sum(b) - 1 > -1``). Elsewhere
    (``c <= 0``) the function is defined apart inside and outside the unit
    circle, by different series, which are not continuations of each other."""
    p, m, n = len(g.ap), len(g.bm), len(g.an)
    radius = unpolarify(abs_(eta)) * end
    inside = lt(radius, 1)
    c_star = m + n - p
    if c_star <= 0:
        return inside
    theta = abs_(unbranched_argument(eta))
    total: Expr = add(*g.ap) - add(*g.bq)
    sector = lt(theta, c_star * pi)
    edge = and_(eq(theta, c_star * pi), eq(radius, 1), gt(re(total), 0))
    return or_(inside, sector, edge)


def _term_up_to(g: MeijerG, sigma: Expr, x: Symbol, upper: Expr) -> Optional[ConditionalExpr]:
    """The integral of ``x**sigma*g`` over ``(0, upper)`` (``upper > 0``)
    and the condition under which it holds; ``None`` when the theorem does
    not apply (``p > q``, an exponent of unknown sign)."""
    try:
        eta, b = _get_coeff_exp(g.argument, x)
    except _CoeffExpValueError:
        return None
    if b.is_extended_negative is True:
        g = _flip_g(g)
        try:
            eta, b = _get_coeff_exp(g.argument, x)
        except _CoeffExpValueError:
            return None
    if b.is_extended_positive is not True or eta == 0:
        return None
    p, q = len(g.ap), len(g.bq)
    if p > q:
        return None
    # t = x**b: the integral of t**(alpha - 1)*g(eta*t)/b over (0, upper**b)
    alpha = (sigma + 1) / b
    end = upper**b
    try:
        h = _g([1 - alpha, *g.an], g.aother, g.bm, [*g.bother, -alpha], eta * end)
    except ValueError:
        # parameters which the G-function refuses (an a_j - b_k a positive integer)
        return None
    conditions: list[Boolean] = [gt(re(alpha + c), 0) for c in g.bm]
    if p == q:
        conditions.append(_regular_on_the_segment(g, eta, end))
    return end**alpha * h / b, and_(*conditions)


def _one_g_up_to(f: Expr, x: Symbol, upper: Expr) -> Optional[ConditionalExpr]:
    """The integral of ``f``, a sum of single G-functions times powers of
    ``x``, over ``(0, upper)`` (section 1 of the module docstring)."""
    fac, po, rest = _split_mul(f, x)
    try:
        _, sigma = _get_coeff_exp(po, x)
    except _CoeffExpValueError:
        return None
    if rest == 1:
        # a power: the representation of the constant would be two
        # G-functions with their singular point at 1
        value = _my_unpolarify(fac * upper**(sigma + 1) / (sigma + 1))
        return value, _my_unpolarify_cond(gt(re(sigma), -1))
    found = _rewrite1(f, x, recursive=False)
    if found is None:
        return None
    fac, po, terms, cond = found
    try:
        _, sigma = _get_coeff_exp(po, x)
    except _CoeffExpValueError:
        return None
    total: Expr = ZERO
    for C, s, g in terms:
        if C == 0:
            continue
        piece = _term_up_to(g, sigma + s, x, upper)
        if piece is None:
            return None
        total = total + C * piece[0]
        cond = and_(cond, piece[1])
        if _is_false(cond):
            return None
    cond = _my_unpolarify_cond(cond)
    if _is_false(cond):
        return None
    value = _my_unpolarify(hyperexpand(fac * total))
    return value, and_(cond, *lower_parameters_defined(value))


def _heaviside_one_g(f: Expr, x: Symbol, upper: Expr) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, upper)`` when ``f*Heaviside(upper -
    x)`` is one G-function of the table (``(1 - x**2)**a*Heaviside(1 -
    x)``, ``log(x)**n*Heaviside(1 - x)``): its integral over ``(0, oo)``,
    a quotient of gamma functions."""
    h = f * heaviside(upper - x)
    if _rewrite1(h, x, recursive=False) is None:
        # the argument x**b of the G-function made x: sqrt(1 - x**2) is
        # sqrt(1 - t)/(2*sqrt(t)), whose Heaviside form is in the table
        found = _rewrite1(f, x, recursive=False)
        if found is None or len(found[2]) != 1:
            return None
        try:
            _, b = _get_coeff_exp(found[2][0][2].argument, x)
        except _CoeffExpValueError:
            return None
        if b == 1 or b.is_extended_positive is not True:
            return None
        t = _dummy('t', 'meijer-heaviside-power', f, positive=True)
        h = _expr(f.subs(x, t**(1 / b))) * t**(1 / b - 1) / b * heaviside(upper**b - t)
        x = t
        if _rewrite1(h, x, recursive=False) is None:
            return None
    found_value = _meijerint_definite_4(h, x)
    if found_value is None or _is_false(found_value[1]):
        return None
    return found_value


def _up_to(f: Expr, x: Symbol, upper: Expr) -> Optional[ConditionalExpr]:
    """The integral over ``(0, upper)`` of one G-function: in its Heaviside
    form, else by the incomplete Mellin transform."""
    found = _heaviside_one_g(f, x, upper)
    if found is None:
        found = _one_g_up_to(f, x, upper)
    return found


def integral_up_to(f: Expr, x: Symbol, upper: Expr, heaviside_form: bool = True) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(0, upper)``, ``upper > 0``: by the
    theorem for one G-function (each form of :func:`._guess_expansion`,
    then term by term), then (with ``heaviside_form``) by the product
    theorem for ``f*Heaviside(upper - x)`` over ``(0, oo)``.

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.functions import elliptic_e, exp
    >>> from sympy_extras.integrals.meijer_substitutions import integral_up_to
    >>> x = Symbol('x')
    >>> integral_up_to(elliptic_e(x**2)*x, x, Integer(1))
    (2/3, True)
    >>> integral_up_to(exp(-x**2), x, Integer(2))
    (sqrt(pi)*erf(2)/2, True)
    """
    d = _dummy('x', 'meijer-up-to', f, positive=True)
    f = f.subs(x, d)
    x = d
    if f == 0:
        return ZERO, true
    # (an end of unknown sign, abs(c): the Heaviside form alone)
    for g in _guess_expansion(f, x) if upper.is_extended_positive is True else []:
        found = _up_to(g, x, upper)
        if found is None and isinstance(g, Add):
            found = _termwise_up_to(g, x, upper, heaviside_form)
        if found is not None:
            return found
    if not heaviside_form:
        return None
    return _meijerint_definite_2(f * heaviside(upper - x), x)


def _termwise_up_to(g: Add, x: Symbol, upper: Expr, heaviside_form: bool) -> Optional[ConditionalExpr]:
    values: list[Expr] = []
    conditions: list[Boolean] = []
    for term in g.args:
        t = _expr(term)
        found = _up_to(t, x, upper)
        if found is None and heaviside_form:
            found = _meijerint_definite_4(t * heaviside(upper - x), x)
        if found is None or _is_false(found[1]):
            return None
        values.append(found[0])
        conditions.append(found[1])
    condition = and_(*conditions)
    if _is_false(condition):
        return None
    return add(*values), condition


# ---------------------------------------------------------------------------
# finite ranges and half lines

def _positive(e: Expr) -> bool:
    return e.is_extended_positive is True


def _real_points(points: set[Expr], lower: Expr, upper: Expr) -> list[Expr]:
    """The real points among ``points`` (and 0), those in ``[lower,
    upper]`` first, then by their distance to the range."""
    candidates = {c for c in points | {ZERO} if c.is_extended_real is True}

    def distance(c: Expr) -> Expr:
        if _positive(lower - c):
            return lower - c
        if not isinstance(upper, Infinity) and _positive(c - upper):
            return c - upper
        return ZERO

    def key(c: Expr) -> tuple[int, float, SortKey]:
        inside = not _positive(lower - c) and (isinstance(upper, Infinity) or not _positive(c - upper))
        dist = distance(c)
        number = float(dist.p) / float(dist.q) if isinstance(dist, Rational) else float('inf')
        return (0 if inside else 1, number, default_sort_key(c))
    # (only points whose place in the range is known)
    known = [c for c in candidates
             if c == lower or c == upper or _positive(c - lower) or _positive(lower - c)]
    return sorted(known, key=key)


#: a piece ``sign*integral(f(c + direction*u), (u, 0, length))``
Piece = tuple[int, Expr, int, Expr]


def _pieces(c: Expr, lower: Expr, upper: Expr) -> Optional[list[Piece]]:
    """The integral over ``(lower, upper)`` (``lower < upper``, finite) as
    integrals over ``(0, d)`` of the translations ``x = c + u`` and the
    reflections ``x = c - u``; ``None`` when the place of ``c`` is not
    known."""
    if c == lower:
        return [(1, c, 1, upper - lower)]
    if c == upper:
        return [(1, c, -1, upper - lower)]
    if _positive(c - lower) and _positive(upper - c):
        return [(1, c, 1, upper - c), (1, c, -1, c - lower)]
    if _positive(lower - c):
        return [(1, c, 1, upper - c), (-1, c, 1, lower - c)]
    if _positive(c - upper):
        return [(1, c, -1, c - lower), (-1, c, -1, c - upper)]
    return None


def _preferred(found: list[ConditionalExpr]) -> Optional[ConditionalExpr]:
    """The first value without a G-function, else the first one."""
    for value in found:
        if not _has(value[0], MeijerG):
            return value
    return found[0] if found else None


def finite_integral(f: Expr, x: Symbol, lower: Expr, upper: Expr, points: set[Expr]) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over the finite range ``(lower, upper)``,
    ``lower < upper`` real, split at a point of ``points`` (or 0) into
    integrals over ``(0, d)`` of translations and reflections of ``f``:
    the points inside the range first, the theorem for one G-function
    first, then the Heaviside forms.

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.integrals.meijer_substitutions import finite_integral
    >>> x = Symbol('x')
    >>> finite_integral(exp(-x**2), x, Integer(-1), Integer(2), {Integer(0)})
    (sqrt(pi)*erf(1)/2 + sqrt(pi)*erf(2)/2, True)
    """
    if not _positive(upper - lower):
        return None
    u = _dummy('u', 'meijer-finite', f)
    found: list[ConditionalExpr] = []
    candidates = _real_points(points, lower, upper)
    for heaviside_form in (False, True):
        for c in candidates:
            pieces = _pieces(c, lower, upper)
            if pieces is None:
                continue
            value = _sum_of_pieces(f, x, u, pieces, heaviside_form)
            if value is None:
                continue
            if not _has(value[0], MeijerG):
                return value
            found.append(value)
    return _preferred(found)


def _sum_of_pieces(f: Expr, x: Symbol, u: Symbol, pieces: Sequence[Piece],
                   heaviside_form: bool) -> Optional[ConditionalExpr]:
    total: Expr = ZERO
    conditions: list[Boolean] = []
    for sign, c, direction, length in pieces:
        if length == 0:
            continue
        found = integral_up_to(f.subs(x, c + direction * u), u, length, heaviside_form)
        if found is None or _is_false(found[1]):
            return None
        total = total + sign * found[0]
        conditions.append(found[1])
    condition = and_(*conditions)
    if _is_false(condition):
        return None
    return total, condition


def half_line_integral(f: Expr, x: Symbol, lower: Expr, points: set[Expr]) -> Optional[ConditionalExpr]:
    """The integral of ``f`` over ``(lower, oo)``, ``lower`` real, by the
    routes the Heaviside form misses: for a point ``c < lower`` the
    inversion ``x = c + 1/u`` onto ``(0, 1/(lower - c))``, which keeps
    monomial arguments monomial (``elliptic_k(1/x**2)/x**3`` over ``(1,
    oo)``); for a point ``c > lower`` the sum of the integrals over ``(c,
    oo)`` and ``(lower, c)``.

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.functions import elliptic_k
    >>> from sympy_extras.integrals.meijer_substitutions import half_line_integral
    >>> x = Symbol('x')
    >>> half_line_integral(elliptic_k(1/x**2)/x**3, x, Integer(1), {Integer(0)})
    (1, True)
    """
    u = _dummy('u', 'meijer-half-line', f, positive=True)
    found: list[ConditionalExpr] = []
    for c in _real_points(points, lower, oo):
        if _positive(lower - c):
            g = _expr(f.subs(x, c + 1 / u)) / u**2
            value = integral_up_to(g, u, 1 / (lower - c), heaviside_form=False)
        elif _positive(c - lower):
            right = _meijerint_definite_2(_expr(f.subs(x, c + u)), u)
            if right is None or _is_false(right[1]):
                continue
            left = integral_up_to(_expr(f.subs(x, c - u)), u, c - lower)
            if left is None or _is_false(left[1]):
                continue
            value = right[0] + left[0], and_(right[1], left[1])
        else:
            continue
        if value is None or _is_false(value[1]):
            continue
        if not _has(value[0], MeijerG):
            return value
        found.append(value)
    return _preferred(found)


# ---------------------------------------------------------------------------
# substitutions

def _monomial(e: Expr, u: Symbol) -> bool:
    """Whether ``e`` is ``c*u**k`` (``c`` and ``k`` free of ``u``)."""
    try:
        _get_coeff_exp(e, u)
    except _CoeffExpValueError:
        return False
    return True


def _binomial(e: Expr, u: Symbol) -> bool:
    """Whether ``e`` is ``c0 + c*u**k`` or a monomial."""
    dependent = [t for t in Add.make_args(expand_mul(e)) if t.has(u)]
    return len(dependent) <= 1 and all(_monomial(t, u) for t in dependent)


def monomial_arguments(e: Expr, u: Symbol) -> bool:
    """Whether every function of ``e`` with ``u`` has a monomial argument
    ``c*u**k`` (an exponential a sum of monomials, a Heaviside function a
    binomial ``c0 + c*u**k``), and every power with ``u`` a binomial base
    and an exponent free of ``u``: the form in which the table of G-functions
    applies, the translations aside.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import besselj, exp, sqrt
    >>> from sympy_extras.integrals.meijer_substitutions import monomial_arguments
    >>> x = Symbol('x')
    >>> monomial_arguments(exp(-x)*besselj(0, sqrt(x))/(x + 1)**2, x)
    True
    >>> monomial_arguments(besselj(0, sqrt(x**2 + 1)), x)
    False
    """
    for node in preorder_traversal(e):
        if not isinstance(node, Expr) or not node.has(u):
            continue
        if isinstance(node, Pow):
            if node.exp.has(u) or not _binomial(node.base, u):
                return False
        elif isinstance(node, Exp):
            if not all(_monomial(t, u) for t in Add.make_args(expand_mul(_expr(node.args[0]))) if t.has(u)):
                return False
        elif isinstance(node, Heaviside):
            if not _binomial(_expr(node.args[0]), u):
                return False
        elif node.is_Function:
            if not all(_monomial(_expr(a), u) for a in node.args if a.has(u)):
                return False
    return True


def _polynomial_coefficients(e: Expr, x: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of ``e`` as a polynomial in ``x``, ``None`` when it
    is not one."""
    coefficients: dict[int, Expr] = {}
    for term in Add.make_args(expand(e)):
        try:
            c, k = _get_coeff_exp(term, x)
        except _CoeffExpValueError:
            return None
        if not isinstance(k, Integer) or k.p < 0:
            return None
        coefficients[k.p] = coefficients.get(k.p, ZERO) + c
    return coefficients


def _inner_arguments(f: Expr, x: Symbol) -> list[Expr]:
    """The arguments of the functions of ``f`` with ``x`` and the bases of
    its powers with ``x``, with the subexpressions of them."""
    found: list[Expr] = []
    for node in preorder_traversal(f):
        if not isinstance(node, Expr) or not node.has(x):
            continue
        if isinstance(node, Pow):
            parts = [node.base]
        elif node.is_Function:
            parts = [_expr(a) for a in node.args if a.has(x)]
        else:
            continue
        for part in parts:
            for sub in preorder_traversal(part):
                if isinstance(sub, Expr) and sub.has(x) and sub not in found:
                    found.append(sub)
    return found


def _ordered_range(lower: Expr, upper: Expr) -> bool:
    return lower == upper or _positive(upper - lower) or isinstance(lower, NegativeInfinity) \
        or isinstance(upper, Infinity)


def _quadratic_changes(f: Expr, x: Symbol, lower: Expr, upper: Expr, u: Symbol) -> list[Change]:
    """``u = (x - x0)**2 + d`` for each quadratic ``a*((x - x0)**2 + d)``
    of the arguments of ``f``; on each side of ``x0`` ``x = x0 +- sqrt(u -
    d)``, ``dx = +-du/(2*sqrt(u - d))``."""
    changes: list[Change] = []
    seen: set[tuple[Expr, Expr]] = set()
    for inner in _inner_arguments(f, x):
        coefficients = _polynomial_coefficients(inner, x)
        if coefficients is None or set(coefficients) - {0, 1, 2} or coefficients.get(2, ZERO) == 0:
            continue
        a2, a1, a0 = coefficients[2], coefficients.get(1, ZERO), coefficients.get(0, ZERO)
        x0 = -a1 / (2 * a2)
        d = a0 / a2 - x0**2
        if d == 0 or (x0, d) in seen or x0.is_extended_real is not True or d.is_extended_real is not True:
            continue
        seen.add((x0, d))
        sides: list[tuple[int, Expr, Expr]] = []
        if not isinstance(lower, NegativeInfinity) and (lower == x0 or _positive(lower - x0)):
            sides.append((1, lower, upper))
        elif not isinstance(upper, Infinity) and (upper == x0 or _positive(x0 - upper)):
            sides.append((-1, lower, upper))
        elif (isinstance(lower, NegativeInfinity) or _positive(x0 - lower)) \
                and (isinstance(upper, Infinity) or _positive(upper - x0)):
            sides += [(-1, lower, x0), (1, x0, upper)]
        else:
            continue
        pieces: list[Substitution] = []
        for sign, left, right in sides:
            root = sqrt(u - d)
            g = _replaced(f, x, x0 + sign * root, u, {inner: a2 * u}) / (2 * root)

            def image(end: Expr) -> Expr:
                return oo if isinstance(end, (Infinity, NegativeInfinity)) else _expr((end - x0)**2 + d)
            if sign > 0:
                pieces.append(Substitution(g, u, image(left), image(right)))
            else:
                # u decreases with x
                pieces.append(Substitution(g, u, image(right), image(left)))
        changes.append(('quadratic', pieces))
    return changes


def _fractional_changes(f: Expr, x: Symbol, lower: Expr, upper: Expr, u: Symbol) -> list[Change]:
    """``u = 1/(x - x1)`` for each linear fractional argument ``(a*x +
    b)/(x - x1)`` of ``f``, on a range on one side of ``x1``."""
    changes: list[Change] = []
    seen: set[Expr] = set()
    for inner in _inner_arguments(f, x):
        numerator, denominator = cancel(inner).as_numer_denom()
        top = _polynomial_coefficients(numerator, x)
        bottom = _polynomial_coefficients(denominator, x)
        if top is None or bottom is None or set(top) - {0, 1} or set(bottom) != {0, 1} \
                or bottom.get(1, ZERO) == 0 or bottom.get(0, ZERO) == 0:
            continue
        x1 = -bottom[0] / bottom[1]
        if x1 in seen or x1.is_extended_real is not True:
            continue
        seen.add(x1)
        if not isinstance(lower, NegativeInfinity) and (lower == x1 or _positive(lower - x1)):
            sign = 1
        elif not isinstance(upper, Infinity) and (upper == x1 or _positive(x1 - upper)):
            sign = -1
        else:
            continue
        # x = x1 + sign/u, dx = -sign*du/u**2, u = sign/(x - x1) > 0:
        # u decreases with x right of x1 and increases left of it

        def image(end: Expr) -> Expr:
            if isinstance(end, (Infinity, NegativeInfinity)):
                return ZERO
            if end == x1:
                return oo
            return _expr(sign / (end - x1))
        g = _replaced(f, x, x1 + sign / u, u, {}) / u**2
        ends = (image(upper), image(lower)) if sign > 0 else (image(lower), image(upper))
        changes.append(('fractional', [Substitution(g, u, ends[0], ends[1])]))
    return changes


def _exponential_changes(f: Expr, x: Symbol, lower: Expr, upper: Expr, u: Symbol) -> list[Change]:
    """``u = exp(-k*x)`` (``k > 0``) when ``x`` enters ``f`` through
    exponentials ``exp(c*x + ...)`` (hyperbolic functions and powers
    ``b**(c*x)`` written so) and polynomials: ``x = -log(u)/k``, ``dx =
    -du/(k*u)``."""
    if f.has(Sinh, Cosh, Tanh, Coth, Sech, Csch):
        f = _rewrite_hyperbolics_as_exp(f)

    def is_power(node: Basic) -> bool:
        return isinstance(node, Pow) and node.exp.has(x) and not node.base.has(x)

    def as_exponential(node: Basic) -> Basic:
        if not isinstance(node, Pow):
            return node
        return exp(node.exp * log(node.base))
    f = _expr(f.replace(is_power, as_exponential))
    rates: list[Expr] = []
    for node in sorted(f.atoms(Exp), key=default_sort_key):
        if not isinstance(node, Exp) or not node.has(x):
            continue
        for term in Add.make_args(_expr(node.args[0])):
            try:
                c, power = _get_coeff_exp(term, x)
            except _CoeffExpValueError:
                continue
            if power == 1:
                rates.append(c)
    if not rates:
        return []
    k = rates[0]
    if k.is_extended_negative is True:
        k = -k
    if k.is_extended_positive is not True:
        return []

    def is_exponential(node: Basic) -> bool:
        return isinstance(node, Exp) and node.has(x)

    def image(node: Basic) -> Basic:
        # exp(c*x + rest) = u**(-c/k)*exp(rest), bottom up
        linear: Expr = ZERO
        rest: list[Expr] = []
        for term in Add.make_args(_expr(node.args[0])):
            try:
                c, power = _get_coeff_exp(term, x)
            except _CoeffExpValueError:
                rest.append(term)
                continue
            if power == 1:
                linear = linear + c
            else:
                rest.append(term)
        return powdenest(u**(-linear / k)) * exp(add(*rest))
    g = _replaced(_expr(f.replace(is_exponential, image)), x, -log(u) / k, u, {}) / (k * u)
    if g.has(x):
        return []

    def end_image(end: Expr) -> Expr:
        if isinstance(end, Infinity):
            return ZERO
        if isinstance(end, NegativeInfinity):
            return oo
        return exp(-k * end)
    # u decreases with x
    return [('exponential', [Substitution(g, u, end_image(upper), end_image(lower))])]


def _replaced(f: Expr, x: Symbol, value: Expr, u: Symbol, rule: dict[Expr, Expr]) -> Expr:
    """``f`` with the subexpressions of ``rule`` replaced, then ``x`` by
    ``value``, the arguments of its functions and the bases of its powers
    cancelled (``1/(u + 1/u)`` is ``u/(u**2 + 1)``), the powers denested."""
    replacement: dict[Basic, Basic] = {old: new for old, new in rule.items()}
    g = _expr(f.xreplace(replacement)) if replacement else f
    g = _expr(g.subs(x, value))

    def chosen(node: Basic) -> bool:
        return isinstance(node, Expr) and (isinstance(node, Pow) or node.is_Function) and node.has(u)

    def tidy(node: Basic) -> Basic:
        if isinstance(node, Pow):
            base = cancel(node.base)
            if isinstance(node.exp, Integer):
                numerator, denominator = base.as_numer_denom()
                return numerator**node.exp / denominator**node.exp
            return powdenest(base)**node.exp
        if isinstance(node, Expr) and node.is_Function:
            return node._evaluated(tuple(cancel(_expr(a)) if a.has(u) else a for a in node.args))
        return node
    return powdenest(_expr(g.replace(chosen, tidy)))


def substitutions(f: Expr, x: Symbol, lower: Expr, upper: Expr) -> list[Change]:
    """The changes of variable which make the arguments of ``f``
    monomials: each a name and the pieces (integrals over ranges in the new
    variable) whose sum is the integral of ``f`` over ``(lower, upper)``;
    empty when the arguments of ``f`` are monomials already
    (:func:`monomial_arguments`) or no change applies.

    >>> from sympy_extras.core import Symbol, Integer, oo
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.meijer_substitutions import substitutions
    >>> x = Symbol('x')
    >>> [(name, [(p.integrand, p.lower, p.upper) for p in pieces])
    ...  for name, pieces in substitutions(x*exp(-sqrt(x**2 + 1)), x, Integer(0), oo)]
    [('quadratic', [(exp(-sqrt(_u))/2, 1, oo)])]
    """
    if monomial_arguments(f, x) or not _ordered_range(lower, upper):
        return []
    u = _dummy('u', 'meijer-substitution', f)
    changes: list[Change] = []
    for found in (_quadratic_changes(f, x, lower, upper, u), _fractional_changes(f, x, lower, upper, u),
                  _exponential_changes(f, x, lower, upper, u)):
        for name, pieces in found:
            if all(not p.integrand.has(x) and monomial_arguments(p.integrand, u) for p in pieces):
                changes.append((name, pieces))
    return changes



# ---------------------------------------------------------------------------
# the cases of the parameters

#: the integral of the problem with a parameter replaced (in the integrand
#: and the ends) by the theorems, without cases
Integrator = Callable[[dict[Basic, Basic]], Optional[ConditionalExpr]]


def _case_budget() -> Optional[float]:
    """The time of each case: a tenth of the time limit."""
    return None if settings.timeout is None else settings.timeout / 10


def _roots_in(e: Expr, p: Symbol) -> list[Expr]:
    """The roots in ``p`` of the numerator of ``e`` when it is a polynomial
    of degree 1 or 2 in ``p``, those which the assumptions on ``p`` allow
    (a positive ``p`` takes the roots known positive)."""
    numerator, _ = cancel(e).as_numer_denom()
    coefficients = _polynomial_coefficients(numerator, p)
    if coefficients is None or any(c.has(p) for c in coefficients.values()):
        return []
    degree = max((k for k, c in coefficients.items() if c != 0), default=0)
    c0, c1 = coefficients.get(0, ZERO), coefficients.get(1, ZERO)
    if degree == 1:
        roots = [-c0 / c1]
    elif degree == 2:
        c2 = coefficients[2]
        root = sqrt(c1**2 - 4 * c2 * c0)
        roots = [(-c1 + root) / (2 * c2), (-c1 - root) / (2 * c2)]
    else:
        return []
    kept: list[Expr] = []
    for value in roots:
        if value.is_number and value.has(Pow):
            # (sympy/sympy#32178, LT3 of sympy/sympy#32173: the root 1 - I/2
            # of s**2 + (1/2 + I)**2 was -(-24 + 32*I)*sqrt(1200 + 1600*I)/1600,
            # whose Eq with a number is not decided)
            value = expand(sqrtdenest(value))
        if p.is_extended_positive is True and value.is_extended_positive is not True:
            continue
        if p.is_extended_negative is True and value.is_extended_negative is not True:
            continue
        if p.is_extended_real is True and value.is_extended_real is not True:
            continue
        if value not in kept:
            kept.append(value)
    return kept


def _isolated_equations(value: Expr, condition: Boolean) -> list[Expr]:
    """The expressions ``e`` whose zeros are isolated values of the
    parameters which the value or its condition leaves out: ``lhs - rhs``
    of the inequations ``Ne(lhs, rhs)`` of the condition, ``z - 1`` for an
    unevaluated G-function of a positive argument ``z`` (the case ``|z| =
    1`` of the expansions of :func:`.hyperexpand`, between ``|z| < 1`` and
    ``|z| > 1``)."""
    found: list[Expr] = []
    for node in sorted(condition.atoms(Ne), key=default_sort_key):
        if isinstance(node, Ne):
            found.append(node.lhs - node.rhs)
    for node in sorted(value.atoms(MeijerG), key=default_sort_key):
        if isinstance(node, MeijerG) and len(node.ap) == len(node.bq):
            z = unpolarify(node.argument)
            if z.free_symbols and z.is_extended_positive is True:
                found.append(z - 1)
    return found


def _numbers_decided(condition: Boolean) -> Boolean:
    """``condition`` with its equations and inequations between numbers
    decided: exactly when the difference expands to 0, numerically when it
    is reliably not 0 (sympy/sympy#32178, LT3 of sympy/sympy#32173: the
    integral of ``bessely(0, (1/2 + I)*x)*exp(-s*x)`` at its isolated
    value ``s = 1 - I/2``, where it diverges, kept the condition
    ``Ne((-1 + I/2)**2/(1/2 + I)**2, -1)``, which is false)."""
    rule: dict[Basic, Basic] = {}
    for node in condition.atoms(Eq, Ne):
        if not isinstance(node, (Eq, Ne)) or node.free_symbols:
            continue
        difference = expand(node.lhs - node.rhs)
        if difference == 0:
            rule[node] = to_boolean(isinstance(node, Eq))
            continue
        number = reliable_complex(difference, 15, {})
        if number is not None and abs(number) > 1e-10:
            rule[node] = to_boolean(isinstance(node, Ne))
    return to_boolean(condition.subs(rule)) if rule else condition


def isolated_value_cases(found: ConditionalExpr, parameters: Sequence[Symbol], integrate: Integrator,
                         limit: int = 2) -> ConditionalExpr:
    """``found`` with the cases of the isolated values of the parameters
    where its condition or its value fail (:func:`_isolated_equations`),
    each computed at the point, ``Eq`` first: ``sin(a*x)*cos(b*x)/x`` over
    ``(0, oo)`` has the case ``a = b``, where the generic value has a
    G-function of argument 1 and the condition ``a**2/b**2 != 1``. At most
    ``limit`` cases, each under a tenth of the time limit."""
    value, condition = found
    pairs: list[tuple[Expr, Boolean]] = []
    conditions: list[Boolean] = []
    seen: set[tuple[Symbol, Expr]] = set()
    for equation in _isolated_equations(value, condition):
        for p in parameters:
            if not equation.has(p):
                continue
            for root in _roots_in(equation, p):
                if len(pairs) >= limit or (p, root) in seen:
                    continue
                seen.add((p, root))
                rule: dict[Basic, Basic] = {p: root}
                got = attempt(lambda: integrate(rule), _case_budget(), native=True)
                if got is None or _is_false(_numbers_decided(got[1])) or got[0].has(MeijerG):
                    continue
                pairs.append((got[0], eq(p, root)))
                conditions.append(and_(eq(p, root), got[1]))
            break
    if not pairs:
        return found
    return piecewise(*pairs, (value, true)), or_(*conditions, condition)


def sign_cases(found: ConditionalExpr, parameters: Sequence[Symbol], integrate: Integrator) -> ConditionalExpr:
    """``found`` with the cases of the sign of a real parameter ``r`` when
    its condition holds for one sign only (``sin(r*x)/x`` over ``(0,
    oo)``, ``r > 0``): the value at ``r = 0``, the generic value on its
    side, the value of the problem at ``r = -t`` (``t > 0``) on the other
    side, each computed and kept when found, under a tenth of the time
    limit."""
    value, condition = found
    if condition is true:
        return found
    for r in parameters:
        if r.is_extended_real is not True or r.is_extended_positive is not None \
                or r.is_extended_negative is not None or r.is_zero is not None:
            continue
        t = Dummy(r.name, positive=True)
        if _my_unpolarify_cond(to_boolean(condition.subs(r, t))) is true:
            side = 1
        elif _my_unpolarify_cond(to_boolean(condition.subs(r, -t))) is true:
            side = -1
        else:
            continue
        to_other: dict[Basic, Basic] = {r: -side * t}
        to_zero: dict[Basic, Basic] = {r: ZERO}
        other = attempt(lambda: integrate(to_other), _case_budget(), native=True)
        zero = attempt(lambda: integrate(to_zero), _case_budget(), native=True)
        generic_side = gt(r, 0) if side > 0 else lt(r, 0)
        other_side = lt(r, 0) if side > 0 else gt(r, 0)
        pairs: list[tuple[Expr, Boolean]] = []
        conditions: list[Boolean] = [generic_side]
        if zero is not None and not _is_false(zero[1]) and not zero[0].has(MeijerG):
            pairs.append((zero[0], eq(r, 0)))
            conditions.append(and_(eq(r, 0), zero[1]))
        pairs.append((value, generic_side))
        if other is not None and not _is_false(other[1]) and not other[0].has(MeijerG):
            back: dict[Basic, Basic] = {t: -side * r}
            pairs.append((_expr(other[0].xreplace(back)), other_side))
            conditions.append(and_(other_side, to_boolean(other[1].xreplace(back))))
        if len(pairs) == 1:
            return found
        # (the three signs, each case found where it is defined: every real r)
        whole = len(pairs) == 3 and all(c is true for c in (zero[1] if zero else false,
                                                            other[1] if other else false))
        return piecewise(*pairs), true if whole else or_(*conditions)
    return found
