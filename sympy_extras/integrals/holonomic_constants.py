"""The particular solution of the differential equation of a parametric
integral: the constants of the general solution fixed by what is known of
the integral at the points of the parameter where it is computed, and at
the ends of the intervals on which the equation holds.

Creative telescoping (:mod:`.telescoping`, :mod:`.reduction`, :mod:`.dfinite`)
gives a linear differential equation

.. math::

    \\sum_{k=0}^{J} a_k(t)\\, I^{(k)}(t) = r(t)

for `I(t) = \\int_a^b F(x, t)\\, dx`, whose general solution
`y_0 + \\sum_j C_j y_j` the linear ODE solvers give. Off the real roots of
the leading coefficient `a_J` (and the poles of `r`) the solutions are
analytic, and the integral is one of them on each interval between those
*singular points*: the constants are fixed separately on each interval, the
integral may be a different solution on each (`\\int_0^\\infty J_0(tx) \\sin(x)/x\\, dx`
is `\\pi/2` for `t < 1` and `\\operatorname{asin}(1/t)` for `t > 1`). On an
interval `(\\ell, h)` the constants come from linear conditions:

* **values at an ordinary point** `t_0` inside: `I^{(k)}(t_0)` is the
  integral of `\\partial_t^k F` at `t_0` (differentiation under the integral
  sign), computed by :func:`~sympy_extras.integrals.definite.definite_integral`;
  one condition per value, the values of several points mixed when the
  derivatives at one are not computed;
* **the behaviour at an end** `e` of the interval (a singular point, `0`,
  `\\pm\\infty`), by Lebesgue's dominated convergence theorem: when
  `|F(x, t)| \\le G(x)` with `G` integrable for `t` near `e` the integral is
  bounded there, and when moreover `F` tends to `F_e(x)` pointwise its limit
  is `\\int_a^b F_e\\, dx` ([Rudin]_, 1.34). The dominating function is
  found factor by factor (:func:`end_behaviour`): `\\cos`, `\\sin` and
  `J_\\nu` (`\\nu \\ge 0`) of real arguments are bounded by `1`, a factor
  continuous on the compact `[a, b] \\times [e, e \\pm \\delta]` is bounded, a
  factor `e^{t^k g(x)}` with `t^k g \\le 0` on the range is bounded by `1`, and
  at `t \\to \\pm\\infty` such a factor with `\\Re g < 0` decreases to `0`
  (monotone domination by its value at a point of the interval); the
  factors free of `t` must be absolutely integrable (of one sign on the
  range, with a finite integral).

  The conditions are read off the basis by *asymptotic elimination*: with
  `I = \\sum_k \\lambda_k g_k` (`g_k` the solutions, `\\lambda_k` linear forms in
  the constants, `\\lambda_0 = 1` for the particular solution), the limits of
  the `g_k` at `e` are taken; if some are infinite, one of them, `g_m`, which
  dominates the others (the limits of `g_k/g_m` finite, `r_k`) is
  eliminated: `I = (\\lambda_m + \\sum_k r_k \\lambda_k) g_m + \\sum_k \\lambda_k (g_k - r_k g_m)`
  with the second sum `o(g_m)`, so that a bounded `I` forces
  `\\lambda_m + \\sum_k r_k \\lambda_k = 0`. When the remaining `g_k` have finite
  limits `\\ell_k`, the limit of the integral gives `\\sum_k \\lambda_k \\ell_k = I(e)`.
  A limit which does not exist (an oscillation) or is not computed stops
  the elimination at that end.

The conditions are collected until they fix every constant (a linear
system of full rank, consistent): the ends of the interval first (they
give the simplest constants: `elliptic_e(t**2)` rather than a combination
of complete elliptic integrals at `t = 1/2` and `t = 2`), then the
ordinary points `0, 1, 2, 1/2, 3, ...` inside. A system which is
inconsistent means that one of its conditions is wrong (an integral not
differentiable under the integral sign there): nothing is claimed.

The module works on the objects of the core and imports no SymPy.

References
==========

.. [Rudin] W. Rudin, Real and Complex Analysis, 3rd ed., McGraw-Hill,
   1987, Theorem 1.34 (dominated convergence) and 1.26 (monotone
   convergence).
.. [Olver] F. W. J. Olver, Asymptotics and Special Functions, Academic
   Press, 1974, chapter 5 (the singular points of linear differential
   equations and the analyticity of their solutions elsewhere).
.. [DLMF] NIST Digital Library of Mathematical Functions, 10.14.1
   (`|J_\\nu(x)| \\le 1` for real `x` and `\\nu \\ge 0`).
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.assumptions.facts import element
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Derivative, diff
from sympy_extras.core.limits import Limit
from sympy_extras.core.logic import Boolean, and_, to_boolean, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational, nan, oo, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import re
from sympy_extras.functions.elementary.exponential import Exp, Log, exp
from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Sin
from sympy_extras.functions.special.bessel import BesselI, BesselJ
from sympy_extras.functions.special.error_functions import Erf, Erfi
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.sets import Reals
from sympy_extras.settings import settings

__all__ = ['Interval', 'parameter_domain', 'singular_points', 'intervals', 'end_behaviour', 'EndBehaviour',
           'asymptotic_behaviour', 'end_conditions', 'fixed_constants']

_ZERO = Integer(0)
_ONE = Integer(1)

#: a linear form ``c_0 + c_1*C_1 + ... + c_n*C_n`` in the constants of the
#: general solution, by its coefficients
Form = list[Expr]

#: what the polynomial layer and the limits raise on an expression they
#: cannot take
_FAILURES = (BasePolynomialError, ValueError, TypeError, NotImplementedError, ZeroDivisionError, AttributeError,
             RecursionError)

#: the entire functions whose composition with a function continuous on a
#: compact set is bounded there
_ENTIRE: Final[tuple[type, ...]] = (Exp, Sin, Cos, Sinh, Cosh, Erf, Erfi)


class Interval:
    """An open interval ``(lower, upper)`` of the real parameter, the ends
    numbers or ``-oo``, ``oo``.

    >>> from sympy_extras.core import Integer, oo, symbols
    >>> from sympy_extras.integrals.holonomic_constants import Interval
    >>> t = symbols('t')
    >>> J = Interval(Integer(1), oo)
    >>> J, J.contains(Integer(2)), J.contains(Integer(1)), J.condition(t)
    (Interval(1, oo), True, False, t > 1)
    """

    def __init__(self, lower: Expr, upper: Expr) -> None:
        self.lower: Final[Expr] = lower
        self.upper: Final[Expr] = upper

    def contains(self, p: Expr) -> bool:
        """Whether the number ``p`` lies strictly inside."""
        if p in (oo, -oo):
            return False
        above = self.lower == -oo or _positive(p - self.lower)
        below = self.upper == oo or _positive(self.upper - p)
        return above and below

    def condition(self, t: Symbol) -> Boolean:
        """``lower < t < upper``, the infinite ends left out."""
        parts: list[Boolean] = []
        if self.lower != -oo:
            parts.append(to_boolean(t > self.lower))
        if self.upper != oo:
            parts.append(to_boolean(t < self.upper))
        result: Boolean = true
        for part in parts:
            result = and_(result, part)
        return result

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Interval) and self.lower == other.lower and self.upper == other.upper

    def __hash__(self) -> int:
        return hash((self.lower, self.upper))

    def __repr__(self) -> str:
        return "Interval(%s, %s)" % (self.lower, self.upper)


def _positive(e: Expr) -> bool:
    """Whether the number ``e`` is positive (decided numerically for the
    algebraic numbers which the assumptions do not decide)."""
    if e.is_positive is True:
        return True
    if e.is_positive is False or e.free_symbols:
        return False
    try:
        value = complex(e.evalf(30))
    except (TypeError, ValueError):
        return False
    return abs(value.imag) < 1e-25 and value.real > 1e-25


def parameter_domain(t: Symbol, assumptions: Assumptions = None) -> Optional[Interval]:
    """The interval of the real line on which the parameter ranges by its
    flags and the assumptions: ``(0, oo)``, ``(-oo, 0)`` or the whole line;
    ``None`` for a parameter not known to be real.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.holonomic_constants import parameter_domain
    >>> parameter_domain(symbols('t', positive=True)), parameter_domain(symbols('t')) is None
    (Interval(0, oo), True)
    """
    if t.is_positive is True or ask(t > 0, assumptions) is True:
        return Interval(_ZERO, oo)
    if t.is_negative is True or ask(t < 0, assumptions) is True:
        return Interval(-oo, _ZERO)
    if t.is_extended_real is True or ask(element(t, Reals), assumptions) is True:
        return Interval(-oo, oo)
    return None


def singular_points(coefficients: Sequence[Expr], rhs: Expr, t: Symbol, domain: Interval) -> Optional[list[Expr]]:
    """The real singular points of ``sum_k a_k(t) I^(k) = rhs`` inside the
    domain, in increasing order: the real roots of the leading coefficient
    and of the denominator of ``rhs`` (when it is a rational function of
    ``t``; its other singularities are not looked for). ``None`` when the
    roots are not found.

    >>> from sympy_extras.core import Integer, oo, symbols
    >>> from sympy_extras.integrals.holonomic_constants import Interval, singular_points
    >>> t = symbols('t')
    >>> singular_points([t, 3*t**2 - 1, t**3 - t], Integer(0), t, Interval(Integer(0), oo))
    [1]
    """
    from sympy_extras.polys.complexrootof import real_roots
    polynomials = [coefficients[-1]]
    if rhs != _ZERO and rhs.is_rational_function(t) is True:
        polynomials.append(together(rhs).as_numer_denom()[1])
    found: list[Expr] = []
    for p in polynomials:
        if not p.has(t):
            continue
        if p.free_symbols - {t}:
            return None
        try:
            roots = real_roots(p, t)
        except _FAILURES:
            return None
        for r in roots:
            if domain.contains(r) and not any(_same(r, s) for s in found):
                found.append(r)
    try:
        return sorted(found, key=lambda r: complex(r.evalf(30)).real)
    except (TypeError, ValueError):
        return None


def _same(r: Expr, s: Expr) -> bool:
    return r == s or cancel(r - s) == _ZERO


def intervals(domain: Interval, points: Sequence[Expr]) -> list[Interval]:
    """The domain cut at the (sorted) points.

    >>> from sympy_extras.core import Integer, oo
    >>> from sympy_extras.integrals.holonomic_constants import Interval, intervals
    >>> intervals(Interval(Integer(0), oo), [Integer(1)])
    [Interval(0, 1), Interval(1, oo)]
    """
    ends = [domain.lower] + list(points) + [domain.upper]
    return [Interval(lo, hi) for lo, hi in zip(ends, ends[1:])]


def _interior_points(J: Interval) -> list[Expr]:
    """Points inside the interval at which the integral may be computed:
    the small integers and halves first, the midpoint of a bounded
    interval, then points near a finite end."""
    candidates: list[Expr] = [_ZERO, _ONE, Integer(2), Rational(1, 2), Integer(3), Integer(-1), Integer(-2),
                  Rational(-1, 2), Integer(-3), Rational(3, 2), Rational(1, 3), Rational(1, 4)]
    found = [c for c in candidates if J.contains(c)]
    if J.lower != -oo and J.upper != oo:
        middle = cancel((J.lower + J.upper)/2)
        if not any(_same(middle, c) for c in found):
            found.append(middle)
    elif J.lower != -oo and not found:
        found.extend([cancel(J.lower + 1), cancel(J.lower + 2)])
    elif J.upper != oo and not found:
        found.extend([cancel(J.upper - 1), cancel(J.upper - 2)])
    return found[:4]


# ---------------------------------------------------------------------------
# The behaviour of the integral at an end of an interval

class EndBehaviour:
    """What is known of ``I(t)`` as ``t`` tends to an end: ``I/scale`` is
    bounded there, and tends to ``value`` when it is known (``None``
    otherwise). Dominated convergence gives the scale ``1``, an
    asymptotic expansion its leading term and the value ``1``.

    >>> from sympy_extras.core import Integer, symbols
    >>> from sympy_extras.functions import exp, sqrt
    >>> from sympy_extras.integrals.holonomic_constants import EndBehaviour
    >>> t = symbols('t')
    >>> EndBehaviour(Integer(1)), EndBehaviour(Integer(1), exp(-t)/sqrt(t))
    (EndBehaviour(bounded, 1), EndBehaviour(1, exp(-t)/sqrt(t)))
    """

    def __init__(self, value: Optional[Expr], scale: Expr = _ONE) -> None:
        self.value: Final[Optional[Expr]] = value
        self.scale: Final[Expr] = scale

    def __repr__(self) -> str:
        if self.scale == _ONE:
            return "EndBehaviour(bounded, %s)" % (self.value,)
        return "EndBehaviour(%s, %s)" % (self.value, self.scale)


def asymptotic_behaviour(F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol,
                         assumptions: Assumptions = None) -> Optional[EndBehaviour]:
    """The leading term of ``Integral(F, (x, a, b))`` as ``t -> oo`` by
    :func:`~sympy_extras.integrals.asymptotic.asymptotic_integral`
    (Watson's lemma, Laplace's method, stationary phase) as the scale of
    an :class:`EndBehaviour` with the value ``1``; ``None`` when it gives
    none.

    >>> from sympy_extras.core import Integer, oo, symbols
    >>> from sympy_extras.functions import exp, cosh
    >>> from sympy_extras.integrals.holonomic_constants import asymptotic_behaviour
    >>> x = symbols('x')
    >>> t = symbols('t', positive=True)
    >>> asymptotic_behaviour(exp(-t*cosh(x)), x, Integer(0), oo, t)
    EndBehaviour(1, sqrt(2)*sqrt(pi)*exp(-t)/(2*sqrt(t)))
    """
    from sympy_extras.core.order import Order
    from .asymptotic import asymptotic_integral
    expansion = attempt(lambda: asymptotic_integral(F, x, a, b, t, 1, assumptions), settings.timeout, native=True)
    if expansion is None:
        return None
    leading = add(*[term for term in Add.make_args(expansion) if isinstance(term, Expr) and not term.has(Order)])
    if leading == _ZERO or not leading.has(t) or leading.has(nan, zoo, oo, -oo, Piecewise):
        return None
    return EndBehaviour(_ONE, leading)


class _Range:
    """The range of integration ``(a, b)``, real, with a real dummy ``xr``
    for ``x`` (positive or negative when the range is) to decide signs."""

    def __init__(self, x: Symbol, a: Expr, b: Expr) -> None:
        self.x: Final[Symbol] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        self.finite: Final[bool] = a not in (oo, -oo) and b not in (oo, -oo)
        if a.is_nonnegative is True:
            xr = Dummy('xr', positive=True)
        elif b.is_nonpositive is True:
            xr = Dummy('xr', negative=True)
        else:
            xr = Dummy('xr', real=True)
        self.xr: Final[Dummy] = xr

    def real(self, e: Expr) -> Expr:
        """``e`` in the real dummy."""
        return as_expr(e._xreplace_evaluated({self.x: self.xr}))

    def facts(self) -> list[Boolean]:
        return self.facts_in(self.xr)

    def facts_in(self, x: Symbol) -> list[Boolean]:
        """The range as statements on ``x``."""
        facts: list[Boolean] = [to_boolean(element(x, Reals))]
        if self.a != -oo:
            facts.append(to_boolean(x > self.a))
        if self.b != oo:
            facts.append(to_boolean(x < self.b))
        return facts


def _real_on(e: Expr, R: _Range, t: Symbol, t_facts: list[Boolean]) -> bool:
    """Whether ``e`` is real for ``x`` in the range and ``t`` real."""
    if e.is_extended_real is True:
        return True
    if e.is_rational_function(R.x, t) is True and not e.has(I):
        return all(s in (R.x, t) or s.is_extended_real is True for s in e.free_symbols)
    real = R.real(e)
    if real.is_extended_real is True:
        return True
    facts = R.facts() + t_facts
    return attempt(lambda: ask(element(real, Reals), facts), _budget(), native=True) is True


def _budget() -> Optional[float]:
    """The time limit of a question to the assumptions: an eighth of the
    time limit of the settings."""
    return settings.timeout/8 if settings.timeout else None


#: points of ``(0, 1)`` mapped into the range, at which a sign change
#: disproves a constant sign quickly
_SAMPLES: Final[tuple[Rational, ...]] = (Rational(1, 7), Rational(2, 7), Rational(1, 2), Rational(5, 7),
                                         Rational(6, 7))


def _changes_sign(real: Expr, R: _Range) -> bool:
    """Whether ``real`` (in the real dummy, free of the parameter) takes
    both signs at sample points of the range: a proof that it has no
    constant sign, the values being reliable ones."""
    from sympy_extras._numeric import reliable_value
    if real.free_symbols - {R.xr}:
        return False
    signs: set[int] = set()
    for s in _SAMPLES:
        if R.finite:
            point = R.a + (R.b - R.a)*s
        elif R.a != -oo:
            point = R.a + s/(1 - s)
        elif R.b != oo:
            point = R.b - s/(1 - s)
        else:
            point = (2*s - 1)/(s*(1 - s))
        value = reliable_value(real, 15, {R.xr: point})
        if value is None or value.is_extended_real is not True:
            continue
        if value.is_positive is True:
            signs.add(1)
        elif value.is_negative is True:
            signs.add(-1)
    return len(signs) == 2


def _sign_on(e: Expr, R: _Range, t_facts: list[Boolean]) -> int:
    """``1`` when ``e >= 0`` on the range, ``-1`` when ``e <= 0``, ``0``
    when this is not known (at once when sample points show both signs;
    the assumptions are asked under a short time limit)."""
    real = R.real(e)
    if real.is_nonnegative is True:
        return 1
    if real.is_nonpositive is True:
        return -1
    if _changes_sign(real, R):
        return 0
    exact = _rational_sign(e, R)
    if exact:
        return exact
    facts = R.facts() + t_facts
    if attempt(lambda: ask(real >= 0, facts), _budget(), native=True) is True:
        return 1
    if attempt(lambda: ask(real <= 0, facts), _budget(), native=True) is True:
        return -1
    return 0


def _rational_sign(e: Expr, R: _Range) -> int:
    """The sign of a rational function of ``x`` alone (rational
    coefficients) without a zero or a pole inside the range: the sign of
    its value at a point inside; ``0`` otherwise (real root isolation)."""
    if not e.has(R.x) or e.free_symbols - {R.x} or e.is_rational_function(R.x) is not True:
        return 0
    numerator, denominator = together(e).as_numer_denom()
    if not (_no_zero_on(numerator, R, closed=False) and _no_zero_on(denominator, R, closed=False)):
        return 0
    point = next(iter(_interior_points(Interval(R.a, R.b))), None)
    if point is None:
        return 0
    value = as_expr(e.subs(R.x, point))
    if _positive(value):
        return 1
    if _positive(-value):
        return -1
    return 0


def _no_zero_on(p: Expr, R: _Range, closed: bool = True) -> bool:
    """Whether the polynomial ``p`` in ``x`` (no other symbol) has no zero
    on the range, closed (its finite ends included) or open."""
    from sympy_extras.polys.complexrootof import real_roots
    if not p.has(R.x):
        return p != _ZERO
    if p.free_symbols - {R.x} or p.is_polynomial(R.x) is not True:
        return False
    try:
        roots = real_roots(p, R.x)
    except _FAILURES:
        return False
    inside = Interval(R.a, R.b)
    return not any(inside.contains(r) or (closed and (_same(r, R.a) or _same(r, R.b))) for r in roots)


def _positive_inside(p: Expr, R: _Range) -> bool:
    """Whether the polynomial ``p`` without a zero inside the range is
    positive there (its sign at a point inside)."""
    point = next(iter(_interior_points(Interval(R.a, R.b))), None)
    return point is not None and _positive(as_expr(p.subs(R.x, point)))


def _continuous_on(e: Expr, R: _Range, closed: bool = True) -> bool:
    """Whether ``e`` (a function of ``x`` only) is continuous on the range,
    closed (finite) or open: polynomials, quotients by polynomials without
    a zero there, entire functions and logarithms of continuous arguments
    (the latter positive), powers of positive continuous bases."""
    x = R.x
    if not e.has(x):
        return e.is_finite is True or not e.has(oo, -oo, zoo, nan)
    if e == x:
        return True
    if isinstance(e, (Add, Mul)):
        return all(_continuous_on(as_expr(a), R, closed) for a in e.args)
    if isinstance(e, Pow):
        exponent = e.exp
        if exponent.has(x):
            return False
        if isinstance(exponent, Integer) and exponent.p >= 0:
            return _continuous_on(e.base, R, closed)
        base = e.base
        if base.is_polynomial(x) is True and not base.free_symbols - {x}:
            if not _no_zero_on(base, R, closed):
                return False
            # an integer power, or a positive base
            return isinstance(exponent, Integer) or _positive_inside(base, R)
        return False
    if isinstance(e, Log):
        argument = e.args[0]
        return isinstance(argument, Expr) and argument.is_polynomial(x) is True \
            and not argument.free_symbols - {x} and _no_zero_on(argument, R, closed) \
            and _positive_inside(argument, R)
    if isinstance(e, _ENTIRE) or (isinstance(e, (BesselJ, BesselI)) and isinstance(e.args[0], Integer)):
        return all(_continuous_on(as_expr(a), R, closed) for a in e.args)
    return False


def _polynomial_in(v: Expr, t: Symbol) -> Optional[dict[int, Expr]]:
    """``v`` as ``sum_k t**k g_k`` with ``g_k`` free of ``t``, or ``None``."""
    if v.is_polynomial(t) is not True:
        return None
    from sympy_extras.core.function import expand
    found: dict[int, Expr] = {}
    for term in Add.make_args(expand(v)):
        coefficient, power = term.as_independent(t, as_Add=False)
        if power == _ONE:
            k = 0
        elif power == t:
            k = 1
        elif isinstance(power, Pow) and power.base == t and isinstance(power.exp, Integer):
            k = power.exp.p
        else:
            return None
        found[k] = add(found.get(k, _ZERO), coefficient)
    return found


class _Domination:
    """The factors of ``F`` sorted out: the part free of ``t`` (to be
    absolutely integrable), the factor multiplied into it for a monotone
    domination at infinity, and whether the pointwise limit is ``0``."""

    def __init__(self) -> None:
        self.free: list[Expr] = []
        self.monotone: list[Expr] = []
        self.vanishes: bool = False
        self.limit_known: bool = True


def _sign_near(end: Expr, direction: str) -> int:
    """The sign of ``t`` close to the end on the side of the interval."""
    if end == oo:
        return 1
    if end == -oo:
        return -1
    if _positive(end) or (end == _ZERO and direction == '+'):
        return 1
    if _positive(-end) or (end == _ZERO and direction == '-'):
        return -1
    return 0


def _real_part(g: Expr, R: _Range) -> Expr:
    """The real part of ``g`` for real ``x`` in the range, in ``x``."""
    return as_expr(re(R.real(g))._xreplace_evaluated({R.xr: R.x}))


def _exponential_factor(v: Expr, R: _Range, t: Symbol, end: Expr, direction: str, J: Interval,
                        found: _Domination) -> bool:
    """A factor ``exp(v)``, ``v`` depending on ``t`` (a polynomial in ``t``
    without a constant term): bounded near the end, or decreasing to ``0``
    at an infinite end."""
    terms = _polynomial_in(v, t)
    if terms is None:
        return False
    if 0 in terms:
        found.free.append(exp(terms.pop(0)))
    sign = _sign_near(end, direction)
    if end in (oo, -oo):
        if len(terms) != 1 or sign == 0:
            return False
        (k, g), = terms.items()
        # |exp(t**k g)| = exp(t**k Re(g)) decreases with |t| when the sign
        # of t**k times Re(g) is negative: monotone domination by its value
        # at a point of the interval, and the limit is 0 where Re(g) < 0
        power_sign = sign if k % 2 else 1
        real = _real_part(g, R)
        s = _sign_on(real, R, [])
        if s == 0 or s == power_sign:
            return False
        anchor = next(iter(_interior_points(J)), None)
        if anchor is None:
            return False
        found.monotone.append(exp(real*anchor**k))
        found.vanishes = found.vanishes or _negative_almost_everywhere(cancel(power_sign*real), R)
        return True
    if all(_bounded_on(g, R) for g in terms.values()):
        # |t**k g| is bounded near the end (continuous on the compact range,
        # or rational without poles and bounded at the infinite ends)
        return True
    if sign == 0:
        return False
    for k, g in terms.items():
        # exp(t**k g) is bounded by 1 near the end when t**k Re(g) <= 0
        power_sign = sign if k % 2 else 1
        real = _real_part(g, R)
        if real != _ZERO and _sign_on(real, R, []) != -power_sign:
            return False
    return True


def _negative_almost_everywhere(e: Expr, R: _Range) -> bool:
    """Whether ``e < 0`` on the open range except at finitely many points
    (``-x``, ``-x**2`` on ``(0, oo)``)."""
    real = R.real(e)
    facts = R.facts()
    if real.is_negative is True or attempt(lambda: ask(real < 0, facts), _budget(), native=True) is True:
        return True
    # e <= 0 with finitely many zeros: a nonzero polynomial
    return e.is_polynomial(R.x) is True and e != _ZERO and \
        (real.is_nonpositive is True or attempt(lambda: ask(real <= 0, facts), _budget(), native=True) is True)


def _bounded_factor(f: Expr, R: _Range, t: Symbol, end: Expr, direction: str, J: Interval,
                    t_facts: list[Boolean], found: _Domination) -> bool:
    """Whether the factor ``f`` (depending on ``t``) is bounded for ``x`` in
    the range and ``t`` near the end (updating ``found``)."""
    x = R.x
    if isinstance(f, Exp):
        argument = f.args[0]
        if not isinstance(argument, Expr):
            return False
        h, v = argument.as_independent(t, as_Add=True)
        if h != _ZERO:
            found.free.append(exp(h))
        return _exponential_factor(v, R, t, end, direction, J, found)
    if isinstance(f, (Sin, Cos)):
        argument = f.args[0]
        if isinstance(argument, Expr) and _real_on(argument, R, t, t_facts):
            if end in (oo, -oo):
                found.limit_known = False
            return True
        return False
    if isinstance(f, BesselJ):
        nu, argument = f.args[0], f.args[1]
        if isinstance(nu, Expr) and isinstance(argument, Expr) and nu.is_extended_real is True \
                and nu.is_nonnegative is True and _real_on(argument, R, t, t_facts):
            # |J_nu(x)| <= 1 for real x and nu >= 0 (DLMF 10.14.1)
            if end in (oo, -oo):
                found.limit_known = False
            return True
        return False
    if end in (oo, -oo) or not R.finite:
        return False
    # a finite end and a finite range: a factor continuous on the compact
    # range times a closed neighbourhood of the end is bounded
    at_end = as_expr(f.subs(t, end))
    if at_end.has(nan, zoo, oo, -oo):
        return False
    if f.is_rational_function(x, t) is True:
        denominator = together(f).as_numer_denom()[1]
        return _no_zero_on(as_expr(denominator.subs(t, end)), R)
    if isinstance(f, Pow) and not f.exp.has(x, t) and f.base.is_polynomial(x, t) is True:
        if f.exp.is_extended_real is True and f.exp.is_positive is True:
            # |b**r| = |b|**r with r > 0 is bounded on compact sets
            return True
        return _continuous_on(at_end, R) and _no_zero_on(as_expr(f.base.subs(t, end)), R)
    if isinstance(f, _ENTIRE) or (isinstance(f, (BesselJ, BesselI)) and isinstance(f.args[0], Integer)):
        return all(a.is_polynomial(x, t) is True for a in f.args if isinstance(a, Expr))
    return False


def _rational_degrees(g: Expr, R: _Range) -> Optional[tuple[Expr, Expr, int]]:
    """``(numerator, denominator, deg(denominator) - deg(numerator))`` of a
    rational function of ``x`` (no other symbol) without a pole on the
    closed range (its finite part), ``None`` otherwise."""
    if g.is_rational_function(R.x) is not True or g.free_symbols - {R.x}:
        return None
    numerator, denominator = together(g).as_numer_denom()
    finite_part = _Range(R.x, R.a if R.a != -oo else Integer(-1) - _cauchy_bound(denominator, R.x),
                         R.b if R.b != oo else Integer(1) + _cauchy_bound(denominator, R.x))
    if not _no_zero_on(denominator, finite_part):
        return None
    try:
        from sympy_extras.polys.polytools import Poly
        gap = Poly(denominator, R.x).degree() - Poly(numerator, R.x).degree()
    except _FAILURES:
        return None
    return numerator, denominator, gap


def _cauchy_bound(p: Expr, x: Symbol) -> Integer:
    """An integer above the moduli of the roots of the polynomial ``p``
    (Cauchy's bound ``1 + max |c_i/c_n|``, rounded up generously)."""
    import math
    from sympy_extras.polys.polytools import Poly
    try:
        coefficients = Poly(p, x).all_coeffs()
        moduli = [abs(complex(c.evalf(20))) for c in coefficients]
    except _FAILURES:
        return Integer(0)
    if len(moduli) < 2 or moduli[0] == 0:
        return Integer(0)
    return Integer(math.ceil(2 + max(m/moduli[0] for m in moduli[1:])))


def _bounded_on(g: Expr, R: _Range) -> bool:
    """Whether ``g`` (free of the parameter) is bounded on the range:
    continuous on a finite closed range, or rational without poles on it
    and bounded at its infinite ends."""
    if not g.has(R.x):
        return g.is_finite is True
    if R.finite and _continuous_on(g, R):
        return True
    found = _rational_degrees(g, R)
    return found is not None and (R.finite or found[2] >= 0)


#: the powers of the distance to a finite end, and of ``x`` at an infinite
#: one, against which an integrable function stays bounded
_LOCAL_POWER: Final = Rational(3, 4)
_TAIL_POWER: Final = Rational(5, 4)


def _integrable_at(A: Expr, R: _Range, end: Expr, direction: str) -> bool:
    """Whether ``A`` (continuous inside the range) is integrable near the
    end: ``A = O(|x - end|**(-3/4))`` at a finite end, ``O(x**(-5/4))`` at
    an infinite one, as limits show."""
    from sympy_extras.assumptions.limits import limit
    from sympy_extras.functions.elementary.complexes import Abs
    x = R.x
    if end in (oo, -oo):
        weighted = A*Abs(x)**_TAIL_POWER
    else:
        weighted = A*Abs(x - end)**_LOCAL_POWER
    found = attempt(lambda: limit(weighted, x, end, direction, R.facts_in(x)), settings.timeout/4
                    if settings.timeout else None, native=True)
    return found is not None and not found.has(oo, -oo, zoo, nan, Limit, AccumBounds, Piecewise) \
        and not found.free_symbols


def _absolutely_integrable(A: Expr, R: _Range, assumptions: Assumptions) -> bool:
    """Whether ``A`` (free of the parameter) is absolutely integrable on the
    range: a rational function without poles on it decreasing at least
    like ``1/x**2`` at its infinite ends; a function continuous on the
    closed finite range; a function continuous inside the range, of one
    sign there, integrable at both ends by the comparison of
    :func:`_integrable_at` (or, failing it, with a finite integral)."""
    from sympy_extras.solvers.linear_ode import has_integral
    from .definite import definite_integral
    if A == _ZERO:
        return True
    rational = _rational_degrees(A, R)
    if rational is not None:
        return R.finite or rational[2] >= 2
    if R.finite and _continuous_on(A, R):
        return True
    if _sign_on(A, R, []) == 0:
        return False
    if _continuous_on(A, R, closed=False) and _integrable_at(A, R, R.a, '+') and _integrable_at(A, R, R.b, '-'):
        return True
    value = attempt(lambda: definite_integral(A, (R.x, R.a, R.b), assumptions, special_values=False),
                    settings.timeout/4 if settings.timeout else None, native=True)
    return value is not None and not has_integral(value) and not value.has(oo, -oo, zoo, nan, Piecewise)


def end_behaviour(F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, end: Expr, direction: str, J: Interval,
                  assumptions: Assumptions = None, value: bool = True) -> Optional[EndBehaviour]:
    """What dominated convergence tells of ``I(t) = Integral(F, (x, a, b))``
    as ``t`` tends to the end of the interval ``J`` from the side
    ``direction`` (``'+'`` at the lower end, ``'-'`` at the upper one):
    ``None`` when no integrable dominating function is found (see the
    module documentation), otherwise the integral is bounded there and
    its limit is the integral of the pointwise limit, computed with
    ``value`` when the limit exists (``0`` when a factor decays
    exponentially at infinity). At a finite end inside the domain of the
    parameter this is the continuity of the integral there.

    Examples
    ========

    >>> from sympy_extras.core import Integer, oo, pi, symbols
    >>> from sympy_extras.functions import exp, cos, besselj
    >>> from sympy_extras.integrals.holonomic_constants import Interval, end_behaviour
    >>> x = symbols('x')
    >>> t = symbols('t', positive=True)
    >>> J = Interval(Integer(0), oo)
    >>> end_behaviour(exp(-x)*besselj(0, t*x), x, Integer(0), oo, t, Integer(0), '+', J)
    EndBehaviour(bounded, 1)
    >>> end_behaviour(exp(t*cos(x)), x, Integer(0), pi, t, Integer(0), '+', J)
    EndBehaviour(bounded, pi)
    >>> end_behaviour(exp(-t*x - 1/x), x, Integer(0), oo, t, oo, '-', J)
    EndBehaviour(bounded, 0)
    >>> end_behaviour(exp(-t*x - 1/x), x, Integer(0), oo, t, Integer(0), '+', J) is None
    True
    """
    from sympy_extras.solvers.linear_ode import has_integral
    from .definite import definite_integral
    if a.free_symbols or b.free_symbols or not (a.is_extended_real and b.is_extended_real):
        return None
    R = _Range(x, a, b)
    t_facts: list[Boolean] = [to_boolean(element(t, Reals))]
    found = _Domination()
    for factor in Mul.make_args(F):
        if not isinstance(factor, Expr):
            return None
        if not factor.has(t):
            found.free.append(factor)
            continue
        if not _bounded_factor(factor, R, t, end, direction, J, t_facts, found):
            return None
    dominating = mul(*(found.free + found.monotone))
    if not _absolutely_integrable(dominating, R, assumptions):
        return None
    if found.vanishes:
        return EndBehaviour(_ZERO)
    if end in (oo, -oo) or not found.limit_known or not value:
        return EndBehaviour(None)
    at_end = as_expr(F.subs(t, end))
    limit_value = attempt(lambda: definite_integral(at_end, (x, a, b), assumptions, special_values=False),
                          settings.timeout, native=True)
    if limit_value is None or has_integral(limit_value) or limit_value.has(oo, -oo, zoo, nan, Piecewise):
        return EndBehaviour(None)
    return EndBehaviour(limit_value)


# ---------------------------------------------------------------------------
# Asymptotic elimination

def _limit(e: Expr, t: Symbol, end: Expr, direction: str) -> Optional[Expr]:
    """The limit of ``e``: a finite number, ``oo``, ``-oo`` or ``zoo``;
    ``None`` when it is not found or does not exist."""
    from sympy_extras.assumptions.limits import limit
    found = attempt(lambda: limit(e, t, end, direction), settings.timeout, native=True)
    if found is None or found.has(t) or found.has(Limit, AccumBounds, nan, Piecewise, Derivative):
        return None
    if found in (oo, -oo, zoo):
        return found
    if found.has(oo, -oo, zoo):
        # I*oo and the like: an infinite limit
        return zoo
    return found


def _infinite(v: Expr) -> bool:
    return v in (oo, -oo, zoo)


def _combine(forms: Sequence[tuple[Expr, Form]], width: int) -> Form:
    total: Form = [_ZERO]*width
    for c, form in forms:
        for i, value in enumerate(form):
            total[i] = add(total[i], mul(c, value))
    return [cancel(v) for v in total]


def end_conditions(functions: Sequence[Expr], t: Symbol, end: Expr, direction: str,
                   behaviour: EndBehaviour) -> list[Form]:
    """The linear conditions on the constants of ``functions[0] + sum_j
    C_j functions[j]`` (the particular solution first) which make it
    bounded at the end, and tend to ``behaviour.value`` when it is known,
    by asymptotic elimination (see the module documentation): the forms
    ``[c_0, c_1, ..., c_n]`` of ``c_0 + sum_j c_j C_j = 0``.

    Examples
    ========

    >>> from sympy_extras.core import Integer, pi, symbols
    >>> from sympy_extras.functions import besseli, besselk
    >>> from sympy_extras.integrals.holonomic_constants import EndBehaviour, end_conditions
    >>> t = symbols('t', positive=True)
    >>> end_conditions([Integer(0), besseli(0, t), besselk(0, t)], t, Integer(0), '+', EndBehaviour(pi))
    [[0, 0, 1], [-pi, 1, 0]]
    """
    width = len(functions)
    terms: list[tuple[Expr, Form]] = []
    for k, f in enumerate(functions):
        form: Form = [_ONE if i == k else _ZERO for i in range(width)]
        if f != _ZERO:
            terms.append((f if behaviour.scale == _ONE else f/behaviour.scale, form))
    found: list[Form] = []
    limits: dict[Expr, Optional[Expr]] = {}

    def limit_of(e: Expr) -> Optional[Expr]:
        if e not in limits:
            limits[e] = _limit(e, t, end, direction)
        return limits[e]

    for _ in range(width + 1):
        terms = [(g, form) for g, form in terms if g != _ZERO and any(v != _ZERO for v in form)]
        values = [limit_of(g) for g, _ in terms]
        if any(v is None for v in values):
            return found
        unbounded = [k for k, v in enumerate(values) if v is not None and _infinite(v)]
        if not unbounded:
            if behaviour.value is not None:
                pairs: list[tuple[Expr, Form]] = [(v, form) for v, (_, form) in zip(values, terms) if v is not None]
                total = _combine(pairs, width)
                total[0] = cancel(total[0] - behaviour.value)
                if any(v != _ZERO for v in total[1:]):
                    found.append(total)
            return found
        # the dominant one among the unbounded functions
        m = unbounded[0]
        ratios: dict[int, Expr] = {}
        for _ in range(len(unbounded)**2 + 1):
            ratios = {}
            restart = False
            for k in unbounded:
                if k == m:
                    continue
                r = _limit(cancel(terms[k][0]/terms[m][0]), t, end, direction)
                if r is None:
                    return found
                if _infinite(r):
                    m = k
                    restart = True
                    break
                ratios[k] = r
            if not restart:
                break
        else:
            return found
        g_m, form_m = terms[m]
        condition = _combine([(_ONE, form_m)] + [(r, terms[k][1]) for k, r in ratios.items()], width)
        if all(v == _ZERO for v in condition[1:]):
            # the particular solution alone dominates: no bounded solution
            return found if condition[0] == _ZERO else []
        found.append(condition)
        updated: list[tuple[Expr, Form]] = []
        for k, (g, form) in enumerate(terms):
            if k == m:
                continue
            if k in ratios and ratios[k] != _ZERO:
                g = add(g, mul(-ratios[k], g_m))
            updated.append((g, form))
        terms = updated
    return found


# ---------------------------------------------------------------------------
# The constants

class _System:
    """Linear conditions on the constants, collected until they fix them;
    a condition which contradicts the others makes the system
    inconsistent (one of them is wrong, and nothing is claimed)."""

    def __init__(self, n: int) -> None:
        self.n: Final[int] = n
        self.forms: list[Form] = []
        self.rank: int = 0
        self.inconsistent: bool = False

    def add(self, form: Form) -> None:
        from sympy_extras.solvers.recurr import _is_zero, _row_reduce
        if all(v == _ZERO for v in form[1:]):
            if not _is_zero(form[0]):
                self.inconsistent = True
            return
        candidate = self.forms + [form]
        try:
            _, pivots = _row_reduce([f[1:] for f in candidate])
        except _FAILURES:
            return
        self.forms = candidate
        self.rank = len(pivots)

    @property
    def full(self) -> bool:
        return self.rank == self.n or self.inconsistent

    def solve(self) -> Optional[list[Expr]]:
        from sympy_extras.solvers.recurr import _is_zero, _row_reduce
        if self.inconsistent or self.rank != self.n:
            return None
        try:
            reduced, pivots = _row_reduce([f[1:] + [-f[0]] for f in self.forms])
        except _FAILURES:
            return None
        if pivots != list(range(self.n)):
            return None
        if any(not _is_zero(row[-1]) for row in reduced[self.n:]):
            return None
        return [reduced[i][-1] for i in range(self.n)]


def _form(e: Expr, constants: Sequence[Symbol]) -> Optional[Form]:
    """The linear form of an expression linear in the constants."""
    zeros: dict[Basic, Basic] = {c: _ZERO for c in constants}
    form: Form = [as_expr(e._xreplace_evaluated(zeros))]
    for c in constants:
        coefficient = diff(e, c)
        if coefficient.has(*constants):
            return None
        form.append(coefficient)
    return form


def _value_at(F: Expr, x: Symbol, a: Expr, b: Expr, t: Symbol, t0: Expr, j: int,
              assumptions: Assumptions) -> Optional[Expr]:
    """``I^(j)(t0)``: the integral of ``d^j F/dt^j`` at ``t = t0``."""
    from sympy_extras.solvers.linear_ode import has_integral
    from .definite import definite_integral
    integrand = as_expr(diff(F, (t, j)).subs(t, t0))
    if integrand.has(nan, zoo):
        return None
    value = attempt(lambda: definite_integral(integrand, (x, a, b), assumptions, special_values=False),
                    settings.timeout, native=True)
    if value is None or has_integral(value) or value.has(Piecewise, nan, zoo, oo, -oo):
        return None
    return value


def fixed_constants(particular: Expr, basis: Sequence[Expr], constants: Sequence[Symbol], F: Expr, x: Symbol,
                    a: Expr, b: Expr, t: Symbol, J: Interval, assumptions: Assumptions = None,
                    ends: bool = True) -> Optional[list[Expr]]:
    """The values of the constants with which ``particular + sum_j C_j
    basis[j]`` is ``Integral(F, (x, a, b))`` on the interval ``J`` of the
    parameter, on which the equation they solve has no singular point:
    from the behaviour of the integral at the ends of ``J`` (with
    ``ends``) and its values at points inside (see the module
    documentation); ``None`` when the conditions found do not fix them
    or contradict each other.

    Examples
    ========

    >>> from sympy_extras.core import Integer, oo, pi, symbols
    >>> from sympy_extras.functions import cos, exp, besseli, besselk
    >>> from sympy_extras.integrals.holonomic_constants import Interval, fixed_constants
    >>> x, C1, C2 = symbols('x C1 C2')
    >>> t = symbols('t', positive=True)
    >>> fixed_constants(Integer(0), [besseli(0, t), besselk(0, t)], [C1, C2], exp(t*cos(x)), x, Integer(0), pi, t,
    ...                 Interval(Integer(0), oo))
    [pi, 0]
    """
    n = len(constants)
    if n == 0:
        return []
    system = _System(n)
    functions = [particular] + list(basis)
    if ends:
        for end, direction in ((J.lower, '+'), (J.upper, '-')):
            if system.full:
                break
            behaviour: Optional[EndBehaviour] = None
            if end == oo:
                behaviour = asymptotic_behaviour(F, x, a, b, t, assumptions)
            if behaviour is None:
                behaviour = attempt(lambda: end_behaviour(F, x, a, b, t, end, direction, J, assumptions),
                                    settings.timeout, native=True)
            if behaviour is None:
                continue
            for form in end_conditions(functions, t, end, direction, behaviour):
                system.add(form)
    general = add(particular, *[mul(c, y) for c, y in zip(constants, basis)])
    order = n
    for t0 in _interior_points(J):
        if system.full:
            break
        for j in range(order):
            if system.full:
                break
            value = _value_at(F, x, a, b, t, t0, j, assumptions)
            if value is None:
                break
            at = as_expr(diff(general, (t, j)).subs(t, t0))
            if at.has(nan, zoo, oo, -oo):
                break
            condition = _form(at - value, constants)
            if condition is None:
                break
            system.add(condition)
    return system.solve()
