r"""Series solutions of ordinary differential equations at a point.

:func:`series_solution` gives the general solution of an ordinary
differential equation as a series at a point ``x0`` (a number, a
parameter, ``oo`` or ``-oo``), truncated with an order term, in the
constants ``C1, C2, ...``, and for a linear equation its basis, the
exponents at the point, the recurrence of the coefficients and, when that
recurrence has two terms, the series summed as hypergeometric functions.
Series solutions are truncated, so they are not part of the default path
of :func:`~sympy_extras.solvers.ode.solve_ode`: they come from this
function only (SymPy's hints ``1st_power_series``,
``2nd_power_series_ordinary`` and ``2nd_power_series_regular``).

**The local variable.** With ``t = x - x0`` (``t = 1/x`` at ``oo``,
``t = -1/x`` at ``-oo``, where ``d/dx = -t**2 d/dt`` and ``t**2 d/dt``)
the equation is rewritten in ``t`` and solved at ``t = 0``.

**Linear equations** ``a_n y^(n) + ... + a_0 y = b``. With
:math:`\theta = t\,d/dt` and :math:`t^i D^i = \theta(\theta - 1)\cdots
(\theta - i + 1)`, the equation multiplied by the right power of ``t``
(and by the common denominator of rational coefficients, or divided by
``a_n`` when the coefficients are other analytic functions, expanded in
series) takes the form

.. math:: \sum_{j \ge 0} t^j P_j(\theta)\, y = g(t), \qquad P_0 \ne 0.

The point is *ordinary* when the ``a_i/a_n`` are analytic there,
*regular singular* when :math:`\deg P_0 = n` otherwise (Fuchs'
criterion), *irregular singular* when :math:`\deg P_0 < n`. ``P_0`` is the
indicial polynomial; its roots are the exponents (``0, 1, ..., n - 1`` at
an ordinary point). A solution

.. math:: y = t^\rho \sum_k \sum_l c_{k,l}\, t^k \frac{\log(t)^l}{l!}

is substituted. On :math:`t^s \log(t)^l/l!` the operator
:math:`\theta` acts as :math:`s + N`, ``N`` the shift ``l -> l - 1`` of the
power of the logarithm, so the coefficient of :math:`t^{\rho + k}` gives
the recurrence

.. math:: P_0(\rho + k + N)\, c_k = g_k - \sum_{j \ge 1} P_j(\rho + k - j + N)\, c_{k - j}

on the vectors :math:`c_k = (c_{k,0}, c_{k,1}, \ldots)`. When
:math:`\rho + k` is no exponent, :math:`P_0(\rho + k + N)` is invertible
(triangular, its diagonal :math:`P_0(\rho + k) \ne 0`); when it is an
exponent of multiplicity :math:`\mu`, :math:`P_0(\rho + k + N) = N^\mu U`
with ``U`` invertible: the components :math:`c_{k,l}`, :math:`l \ge \mu`
are determined and :math:`c_{k,0}, \ldots, c_{k,\mu-1}` are free, the
:math:`\mu` new constants of the exponent. The exponents are grouped in
classes modulo the integers and each class is computed from its least
element: this is Frobenius' method with all its cases at once, the
logarithms appearing exactly where the recurrence needs them (exponents
which coincide or differ by integers), and at an ordinary point it is the
Taylor series. The constant of the exponent ``rho + k`` is the
coefficient of :math:`t^{\rho + k}` (of :math:`t^{\rho + k} \log(t)^l/l!`
for the ``l``-th constant of a repeated exponent), the coefficient being
zero in the other basis series: at an ordinary point ``C1 = y(x0)``,
``C2 = y'(x0)``, ``C3 = y''(x0)/2``, ... At an irregular singular point
the :math:`\deg P_0` solutions of this form are formal ones, divergent in
general (:attr:`SeriesSolution.complete` is false: the other solutions
have exponential parts, see :mod:`sympy_extras.solvers.irregular`).

The recurrence of the coefficients :math:`a(s)` of :math:`t^s` is
:math:`\sum_j P_j(s - j)\, a(s - j) = g_s` (:class:`CoefficientRecurrence`,
for polynomial coefficients). When it has two terms,
:math:`a(s)/a(s - m) = -P_m(s - m)/P_0(s)` is a hypergeometric term and
the series of the exponent :math:`\rho` without logarithm is
:math:`t^\rho\,{}_pF_q(a; b; z t^m)` with :math:`a_i = (\rho - \alpha_i)/m`
over the roots of :math:`P_m`, :math:`b_i = 1 + (\rho - \beta_i)/m` over
the other roots of :math:`P_0`, :math:`z = -(\operatorname{lc} P_m /
\operatorname{lc} P_0)\, m^{\deg P_m - \deg P_0}`; a series which
terminates is its own sum. The general solution so summed (expanded by
:func:`~sympy_extras.simplify.hyperexpand.hyperexpand`) is checked
numerically before it is given (:meth:`SeriesSolution.closed_form`,
computed when it is asked for; ``None`` when a series has logarithms or
the point is irregular; without ``settings.numerical_checks`` the sum is
given unchecked).

**Nonlinear equations** at an ordinary point: the equation is solved for
the highest derivative, :math:`y^{(n)} = F(t, y, \ldots, y^{(n-1)})` (one
series for each branch), and the Taylor coefficients come from the total
derivatives of ``F`` (the Taylor series "by the equation"), the constants
being :math:`C_{i+1} = y^{(i)}(x_0)/i!`. Where ``F`` is not analytic
(a singular point, as ``x = 0`` for the Lane-Emden equation
:math:`y'' + 2y'/x + y^5 = 0`), the power series solutions
:math:`\sum c_k t^k` are found by undetermined coefficients: the
coefficient of the least power of ``t`` in the equation with
:math:`c_0 + \ldots + c_{k-1} t^{k-1} + c\, t^k` substituted is linear
in ``c``, :math:`a + I(k)\, c` with ``I`` the indicial polynomial of the
linearised equation; ``c_k = -a/I(k)``, or a new constant when ``a`` and
``I(k)`` vanish (``c_0`` when every value of ``c_0`` is allowed). The
kind of the point is then ``'singular'``, and
:attr:`SeriesSolution.complete` is false when there are fewer constants
than the order (the other solutions are no power series); no solution is
given when ``c_0`` is restricted to finitely many values or a coefficient
has no solution (a logarithm). Initial values at such a point set the
coefficients :math:`c_i = y^{(i)}(x_0)/i!` which are constants and must
agree with those which the equation fixes.

**Truncation.** With real exponents (rational, or real algebraic
numbers) the series has every term below :math:`t^N` and the order term
:math:`O(t^N \log(t)^L)`, ``L`` the highest power of the logarithm, where
``N = n + rho_min`` for the least exponent ``rho_min`` (``n`` the argument),
raised to ``rho_max + 1`` if needed so that the leading term of every
solution is kept: ``O(x**6)`` for ``n = 6`` at an ordinary point. Other
exponents (complex, or depending on parameters) are not comparable: each
class of exponents ``rho`` is written :math:`t^\rho(\ldots + O(t^K))` with
``K = n`` terms (more when another exponent of the class is further
away). The residual of a series of order ``O(t**N)`` in the equation
multiplied by :math:`t^{n}` is :math:`O(t^N)`.

**Parameters.** The exponents are grouped for generic values of the
parameters (``nu`` and ``-nu`` are two classes); the isolated values at
which the series is undefined (a denominator :math:`P_0(\rho + k)` of the
computed terms vanishes) or no longer general (two exponents coincide)
get cases of their own, computed again at the value
(:mod:`sympy_extras._special_values`, docs/conventions.md).

The module works on the objects of the core and imports no SymPy.

Examples
========

>>> from sympy_extras.core import Function, Symbol, Integer
>>> from sympy_extras.solvers.series_ode import series_solution
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> s, = series_solution(y.diff(x, 2) + y, y)
>>> s.equation
Eq(y(x), C2*(x**5/120 - x**3/6 + x) + C1*(x**4/24 - x**2/2 + 1) + O(x**6))
>>> s.closed_form()
C1*cos(x) + C2*sin(x)
>>> s.recurrence
CoefficientRecurrence(s*(s - 1)*a(s) + a(s - 2) = 0)

Bessel's equation of order 0 at its regular singular point: the second
solution has a logarithm.

>>> s, = series_solution(x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y, y)
>>> s.kind, s.exponents
('regular singular', ((0, 2),))
>>> s.basis[0]
x**4/64 - x**2/4 + 1
>>> s.basis[1]
-3*x**4/128 + x**2/4 + (x**4/64 - x**2/4 + 1)*log(x)

A nonlinear equation, with an initial value:

>>> s, = series_solution(y.diff(x) - y**2, y, ics={y.func(Integer(0)): Integer(1)})
>>> s.series
1 + x + x**2 + x**3 + x**4 + x**5 + O(x**6)

References
==========

.. [1] G. Frobenius, Über die Integration der linearen Differentialgleichungen
       durch Reihen, J. reine angew. Math. 76 (1873), 214-235.
.. [2] E. L. Ince, *Ordinary Differential Equations*, Dover, 1956,
       chapter XVI (the method of Frobenius: exponents differing by
       integers, logarithmic solutions) and section 3.31 (Taylor series).
.. [3] C. M. Bender, S. A. Orszag, *Advanced Mathematical Methods for
       Scientists and Engineers*, McGraw-Hill, 1978, chapter 3 (ordinary,
       regular and irregular singular points, the point at infinity).
.. [4] E. G. C. Poole, *Introduction to the Theory of Linear Differential
       Equations*, Oxford, 1936, chapter V (the operator theta, the
       indicial equation).
.. [5] J. van der Hoeven, Fast evaluation of holonomic functions near and
       in regular singularities, J. Symbolic Comput. 31 (2001), 717-743
       (the logarithms as a nilpotent shift).
"""
from __future__ import annotations

from math import factorial
from typing import Callable, Final, Literal, Mapping, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, Subs, diff, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational, nan, oo, zoo
from sympy_extras.core.order import Order
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import settings
from sympy_extras._timeout import attempt

__all__ = ['series_solution', 'SeriesSolution', 'CoefficientRecurrence', 'classify_point']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: the most isolated values of the parameters which get cases of their own
#: (each pole of the computed coefficients is one)
_MAX_POINTS = 12

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)

#: the kind of a point of a linear equation (``'ordinary'`` for the Taylor
#: series of a nonlinear one)
PointKind = Literal['ordinary', 'regular singular', 'irregular singular', 'singular']

#: the initial values ``{y(x0): v0, y'(x0): v1, ...}``, the derivatives
#: written ``Subs(Derivative(y(x), x), x, x0)`` (``y(x).diff(x).subs(x, x0)``)
InitialValues = Mapping[Basic, ExprLike]

#: a vector of coefficients: the particular part first, then one entry for
#: each constant of the class
_Vec = list[Expr]
#: a vector for each power ``l`` of the logarithm (the coefficient of
#: ``t**s log(t)**l / l!``)
_LogVec = list[_Vec]
#: a polynomial in theta, dense, lowest degree first
_Dense = list[Expr]


# ---------------------------------------------------------------------------
# helpers

def _sum(terms: Sequence[Expr]) -> Expr:
    return add(*terms) if terms else _ZERO


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _tidy(e: Expr) -> Expr:
    """A normal form of a coefficient: rational functions of the
    parameters cancelled, algebraic numbers expanded with rational
    denominators."""
    if isinstance(e, Rational):
        return e
    if not e.free_symbols:
        from sympy_extras.simplify.radsimp import radsimp
        try:
            return expand(radsimp(expand(e)))
        except _FAILURES:
            return expand(e)
    try:
        return cancel(e)
    except _FAILURES:
        return expand(e)


def _quotient(a: Expr, b: Expr) -> Expr:
    return _tidy(mul(a, Pow(b, Integer(-1)).doit()) if not isinstance(b, Rational) else mul(a, Integer(1)/b))


def _is_zero(e: Expr) -> bool:
    return e == _ZERO


def _undefined(e: Expr) -> bool:
    return e.has(nan, zoo, oo, -oo) or e == nan


# ---------------------------------------------------------------------------
# polynomials in theta

def _falling(i: int, sign: int = 1) -> _Dense:
    """The coefficients of ``theta (theta - 1) ... (theta - i + 1)``."""
    p: list[int] = [1]
    for j in range(i):
        # p * (theta - j)
        q = [0]*(len(p) + 1)
        for d, c in enumerate(p):
            q[d + 1] += c
            q[d] -= j*c
        p = q
    return [Integer(c) for c in p]


def _dense_expr(p: _Dense, theta: Expr) -> Expr:
    return _sum([mul(c, theta**d) for d, c in enumerate(p) if not _is_zero(c)])


def _trimmed(p: _Dense) -> _Dense:
    q = list(p)
    while q and _is_zero(q[-1]):
        q.pop()
    return q


def _taylor_shift(p: _Dense, s: Expr) -> _Dense:
    """The coefficients of ``p(s + u)`` in ``u``: ``p^(i)(s)/i!``."""
    n = len(p)
    if n == 0:
        return []
    powers: list[Expr] = [_ONE]
    for _ in range(n):
        powers.append(_tidy(mul(powers[-1], s)) if not isinstance(s, Rational) else powers[-1]*s)
    result: _Dense = []
    for i in range(n):
        terms: list[Expr] = []
        for d in range(i, n):
            c = p[d]
            if not _is_zero(c):
                terms.append(mul(Integer(_binomial(d, i)), c, powers[d - i]))
        result.append(_tidy(_sum(terms)))
    return result


def _binomial(n: int, k: int) -> int:
    return factorial(n)//(factorial(k)*factorial(n - k))


# ---------------------------------------------------------------------------
# the local variable

class _Chart:
    """The local variable ``t`` at the point: ``x = x0 + t``, ``x = 1/t``
    at ``oo``, ``x = -1/t`` at ``-oo``."""

    def __init__(self, x: Symbol, x0: Expr) -> None:
        self.x: Final[Symbol] = x
        self.x0: Final[Expr] = x0
        self.t: Final[Symbol] = Dummy('t')
        self.side: Final[int] = 1 if isinstance(x0, Infinity) else -1 if isinstance(x0, NegativeInfinity) else 0

    def x_of_t(self) -> Expr:
        if self.side == 0:
            return add(self.x0, self.t)
        return mul(Integer(self.side), Pow(self.t, Integer(-1)).doit())

    def t_of_x(self) -> Expr:
        if self.side == 0:
            return add(self.x, mul(Integer(-1), self.x0))
        return mul(Integer(self.side), Pow(self.x, Integer(-1)).doit())

    def log_t(self) -> Expr:
        """``log(t)`` in ``x``."""
        if self.side == 0:
            return log(self.t_of_x())
        return mul(Integer(-1), log(mul(Integer(self.side), self.x)))

    def power(self, e: Expr) -> Expr:
        """``t**e`` in ``x``."""
        if self.side == 0:
            return Pow(self.t_of_x(), e).doit()
        return Pow(mul(Integer(self.side), self.x), mul(Integer(-1), e)).doit()

    def order(self, N: Expr, logs: int) -> Expr:
        """``O(t**N log(t)**logs)`` in ``x``."""
        base: Expr = self.power(N)
        if logs:
            base = mul(base, Pow(log(self.x if self.side != 0 else self.t_of_x()), Integer(logs)).doit())
        return Order(base, (self.x, self.x0))

    def derivatives(self, u: Expr, r: int) -> list[Expr]:
        """``y, y', ..., y^(r)`` in ``u(t)`` and its derivatives."""
        found: list[Expr] = [u]
        for _ in range(r):
            d = diff(found[-1], self.t)
            if self.side != 0:
                d = mul(Integer(-self.side), Pow(self.t, Integer(2)).doit(), d)
            found.append(expand(d))
        return found

    def in_x(self, e: Expr) -> Expr:
        """An expression in ``t`` written in ``x``."""
        return _replaced(e, {self.t: self.t_of_x()})


def _variable(f: AppliedUndef) -> Symbol:
    if len(f.args) != 1 or not isinstance(f.args[0], Symbol):
        raise ValueError("%s is not a function of one symbol" % (f,))
    return f.args[0]


def _as_zero(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        lhs, rhs = equation.lhs, equation.rhs
        if isinstance(lhs, Expr) and isinstance(rhs, Expr):
            return add(lhs, mul(Integer(-1), rhs))
        raise TypeError("%s is not an equation of expressions" % (equation,))
    if not isinstance(equation, Expr):
        raise TypeError("%s is not an equation" % (equation,))
    return equation


def _order_of(e: Expr, f: AppliedUndef, x: Symbol) -> int:
    n = 0
    for d in e.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == f:
            n = max(n, sum(int(count) for v, count in d.variable_count if v == x))
    return n


def _in_t(e: Expr, f: AppliedUndef, chart: _Chart, r: int) -> tuple[Expr, AppliedUndef]:
    """The equation in the local variable, for the function ``u(t)``."""
    u = Function('u')(chart.t)
    derivatives = chart.derivatives(u, r)
    rule: dict[Basic, Basic] = {}
    for i in range(r, 0, -1):
        rule[f.diff(chart.x, i)] = derivatives[i]
    rule[f] = u
    moved = _replaced(e, rule)
    moved = _replaced(moved, {chart.x: chart.x_of_t()})
    if moved.has(chart.x):
        raise ValueError("%s is not an ordinary differential equation in %s" % (e, f))
    return moved, u


# ---------------------------------------------------------------------------
# series of the coefficients

#: a term ``coefficient * t**exponent * log(t)**power``
_Term = tuple[Expr, int, Expr]


def _terms(e: Expr, t: Symbol) -> Optional[list[_Term]]:
    """The terms of an expanded sum of ``c t**e log(t)**l``, ``None`` for
    another shape."""
    found: list[_Term] = []
    for term in Add.make_args(expand(e)):
        if _is_zero(term):
            continue
        coefficient, rest = term.as_independent(t, as_Add=False)
        exponent: Expr = _ZERO
        logs = 0
        for factor in Mul.make_args(rest):
            if factor == _ONE:
                continue
            if factor == t:
                exponent = add(exponent, _ONE)
            elif isinstance(factor, Pow) and factor.base == t and not factor.exp.has(t):
                exponent = add(exponent, factor.exp)
            elif isinstance(factor, Log) and factor.args[0] == t:
                logs += 1
            elif (isinstance(factor, Pow) and isinstance(factor.base, Log) and factor.base.args[0] == t
                  and isinstance(factor.exp, Integer) and int(factor.exp) > 0):
                logs += int(factor.exp)
            else:
                return None
        found.append((exponent, logs, coefficient))
    return found


def _series_terms(e: Expr, t: Symbol, order: int) -> Optional[list[_Term]]:
    """The terms of the series of ``e`` at ``t = 0`` below ``t**order``
    (all of them for a polynomial in ``t``, ``log(t)`` and powers of
    ``t``), ``None`` when it is not of that form."""
    exact = _terms(e, t)
    if exact is not None:
        return exact
    limit = settings.timeout
    found = attempt(lambda: e.series(t, Integer(0), order), limit, native=True)
    if found is None:
        return None
    return _terms(found.removeO(), t)


def _laurent(e: Expr, t: Symbol, order: int) -> Optional[dict[int, Expr]]:
    """The Laurent coefficients of ``e`` below ``t**order``, ``None`` when
    the series has other powers or logarithms."""
    found = _series_terms(e, t, order)
    if found is None:
        return None
    result: dict[int, Expr] = {}
    for exponent, logs, c in found:
        if logs or not isinstance(exponent, Integer):
            return None
        k = int(exponent)
        if k < order:
            result[k] = add(result.get(k, _ZERO), c)
    return {k: _tidy(c) for k, c in result.items() if not _is_zero(_tidy(c))}


def _polynomial(e: Expr, t: Symbol) -> Optional[dict[int, Expr]]:
    from .kovacic import _coefficients
    try:
        return _coefficients(e, t)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# the operator sum_j t**j P_j(theta)

class _ThetaForm:
    """``sum_j t**j P_j(theta) y = g(t)``: the ``P_j`` (all of them when
    ``exact``, the first ``len(polys)`` otherwise), the forcing ``g`` and
    the order ``r``."""

    def __init__(self, polys: list[_Dense], exact: bool, forcing: Expr, t: Symbol, r: int) -> None:
        self.polys: Final[list[_Dense]] = polys
        self.exact: Final[bool] = exact
        self.forcing: Final[Expr] = forcing
        self.t: Final[Symbol] = t
        self.r: Final[int] = r

    def P(self, j: int) -> _Dense:
        return self.polys[j] if j < len(self.polys) else []

    def kind(self) -> PointKind:
        """The kind of the point (the valuations of the coefficients of
        ``D**i`` in ``sum_j t**j P_j(theta)``)."""
        r = self.r
        if len(_trimmed(self.P(0))) - 1 < r:
            return 'irregular singular'
        # P_j = sum_i pi_{j,i} theta^(i falling): the coefficient of D**i is sum_j pi_{j,i} t**(i + j)
        valuations: dict[int, int] = {}
        for j in range(min(len(self.polys), r + 1)):
            falling = _in_falling_basis(self.P(j))
            for i, c in enumerate(falling):
                if not _is_zero(c) and i not in valuations:
                    valuations[i] = i + j
        top = valuations.get(r, r)
        if all(v >= top for v in valuations.values()):
            return 'ordinary'
        return 'regular singular'


def _in_falling_basis(p: _Dense) -> _Dense:
    """The coefficients of ``p`` in the basis ``theta^(i falling)``."""
    q = list(_trimmed(p))
    result: _Dense = [_ZERO]*len(q)
    while q:
        d = len(q) - 1
        c = q[d]
        result[d] = c
        falling = _falling(d)
        q = _trimmed([_tidy(add(q[i], mul(Integer(-1), c, falling[i]))) for i in range(d + 1)])
        if len(q) > d:
            raise ValueError("no reduction")
    return result


def _exact_theta_form(a: list[Expr], b: Expr, t: Symbol) -> Optional[_ThetaForm]:
    """The operator of rational coefficients, cleared of denominators."""
    from .linear_ode import _lcm
    r = len(a) - 1
    denominators: list[Expr] = []
    for c in a:
        if not _is_zero(c):
            num, den = _tidy(c).as_numer_denom()
            if _polynomial(num, t) is None or _polynomial(den, t) is None:
                return None
            denominators.append(den)
    try:
        M = _lcm(denominators)
    except _FAILURES:
        return None
    polynomials: list[dict[int, Expr]] = []
    for c in a:
        p = _polynomial(_tidy(mul(c, M)), t)
        if p is None:
            return None
        polynomials.append(p)
    # w_i = p_i t**(-i): the exponents i - v_i
    shift = max(i - min(p) for i, p in enumerate(polynomials) if p)
    top = max(max(p) - i for i, p in enumerate(polynomials) if p) + shift
    polys: list[_Dense] = []
    for j in range(top + 1):
        P: _Dense = []
        for i, p in enumerate(polynomials):
            c = p.get(j - shift + i, _ZERO)
            if not _is_zero(c):
                P = _added(P, [mul(c, f) for f in _falling(i)])
        polys.append([_tidy(c) for c in P])
    forcing = _tidy(mul(b, M, Pow(t, Integer(shift)).doit())) if not _is_zero(b) else _ZERO
    return _ThetaForm(polys, True, forcing, t, r)


def _added(p: _Dense, q: _Dense) -> _Dense:
    n = max(len(p), len(q))
    return [add(p[i] if i < len(p) else _ZERO, q[i] if i < len(q) else _ZERO) for i in range(n)]


def _series_theta_form(a: list[Expr], b: Expr, t: Symbol, terms: int) -> Optional[_ThetaForm]:
    """The first ``terms`` of the operator of analytic coefficients
    ``a_i/a_n`` expanded in series (``None`` when one has no Laurent
    series at the point)."""
    r = len(a) - 1
    order = terms + r + 2
    expansions: list[dict[int, Expr]] = []
    for c in a:
        if _is_zero(c):
            expansions.append({})
            continue
        found = _laurent(_tidy(mul(c, Pow(a[r], Integer(-1)).doit())), t, order)
        if found is None:
            return None
        expansions.append(found)
    shift = max(i - min(p) for i, p in enumerate(expansions) if p)
    if shift > order:
        return None
    # the P_j known from the expansions: j - shift + i < order for every i
    known = min(order + shift - i for i in range(r + 1))
    polys: list[_Dense] = []
    for j in range(max(known, 1)):
        P: _Dense = []
        for i, p in enumerate(expansions):
            c = p.get(j - shift + i, _ZERO)
            if not _is_zero(c):
                P = _added(P, [mul(c, f) for f in _falling(i)])
        polys.append([_tidy(c) for c in P])
    forcing = _tidy(mul(b, Pow(a[r], Integer(-1)).doit(), Pow(t, Integer(shift)).doit())) \
        if not _is_zero(b) else _ZERO
    return _ThetaForm(polys, False, forcing, t, r)


# ---------------------------------------------------------------------------
# the exponents and their classes

def _integer_difference(a: Expr, b: Expr) -> Optional[int]:
    """``a - b`` when it is an integer, ``None`` when it is not (or not
    for generic values of the parameters); ``ValueError`` when a numerical
    difference is too close to an integer to be decided."""
    d = expand(add(a, mul(Integer(-1), b)))
    if isinstance(d, Integer):
        return int(d)
    if d.free_symbols:
        return None
    d = _tidy(d)
    if isinstance(d, Integer):
        return int(d)
    if isinstance(d, Rational):
        return None
    from sympy_extras._numeric import reliable_complex
    value = reliable_complex(d, 30)
    if value is None:
        raise ValueError("the difference %s of two exponents is not decided" % (d,))
    k = round(value.real)
    if abs(value.imag) > 1e-20 or abs(value.real - k) > 1e-20:
        return None
    from sympy_extras._numeric import proved_zero
    if proved_zero(add(d, Integer(-k))):
        return k
    raise ValueError("the difference %s of two exponents is not decided" % (d,))


class _Class:
    """A class of exponents modulo the integers: the least one ``base``,
    the offsets of the exponents with their multiplicities, the forcing
    terms of the class (offset -> coefficient of ``t**s log(t)**l/l!``
    for each ``l``) and the number of terms computed."""

    def __init__(self, base: Expr) -> None:
        self.base: Expr = base
        self.roots: dict[int, int] = {}
        self.forcing: dict[int, dict[int, Expr]] = {}
        self.length: int = 0

    def rebase(self, by: int) -> None:
        """Move the base ``by`` (a negative integer) down."""
        self.base = _tidy(add(self.base, Integer(by)))
        self.roots = {k - by: m for k, m in self.roots.items()}
        self.forcing = {k - by: v for k, v in self.forcing.items()}

    def offset(self, e: Expr) -> Optional[int]:
        """The offset of ``e`` in the class (rebasing it when ``e`` is
        below the base), ``None`` when ``e`` is in another class."""
        d = _integer_difference(e, self.base)
        if d is None:
            return None
        if d < 0:
            self.rebase(d)
            return 0
        return d

    def multiplicity(self) -> int:
        return sum(self.roots.values())

    def last_root(self) -> int:
        return max(self.roots) if self.roots else -1


def _classes(roots: dict[Expr, int], forcing: list[_Term]) -> list[_Class]:
    classes: list[_Class] = []
    for rho, m in roots.items():
        for c in classes:
            k = c.offset(rho)
            if k is not None:
                c.roots[k] = c.roots.get(k, 0) + m
                break
        else:
            c = _Class(rho)
            c.roots[0] = m
            classes.append(c)
    for exponent, logs, coefficient in forcing:
        for c in classes:
            k = c.offset(exponent)
            if k is not None:
                break
        else:
            c = _Class(exponent)
            classes.append(c)
            k = 0
        # t**s log(t)**l = l! * (t**s log(t)**l / l!)
        slot = c.forcing.setdefault(k, {})
        slot[logs] = add(slot.get(logs, _ZERO), mul(Integer(factorial(logs)), coefficient))
    return classes


def _real_number(e: Expr) -> Optional[float]:
    """The value of a real number, ``None`` for a complex one or an
    expression with parameters."""
    if isinstance(e, Rational):
        return float(e.p)/float(e.q)
    if e.free_symbols or e.is_real is not True:
        return None
    from sympy_extras._numeric import reliable_complex
    value = reliable_complex(e, 20)
    if value is None or value.imag != 0:
        return None
    return value.real


# ---------------------------------------------------------------------------
# Frobenius' recurrence

def _apply(q: _Dense, c: _LogVec) -> _LogVec:
    """``(sum_i q_i N**i) c``, ``(N c)_l = c_(l + 1)``."""
    size = len(c)
    width = len(c[0])
    result: _LogVec = []
    for l in range(size):
        vector: _Vec = []
        for m in range(width):
            terms = [mul(q[i], c[l + i][m]) for i in range(len(q)) if l + i < size
                     and not _is_zero(q[i]) and not _is_zero(c[l + i][m])]
            vector.append(_sum(terms))
        result.append(vector)
    return result


def _class_coefficients(op: _ThetaForm, cls: _Class, logs: int) -> tuple[list[_LogVec], list[tuple[int, int]]]:
    """The coefficients ``c_k`` of the class, ``k < cls.length``, as
    vectors over the particular part and the constants of the class, and
    the constants: ``(offset, power of the logarithm)`` for each."""
    constants: list[tuple[int, int]] = []
    for k in sorted(cls.roots):
        for l in range(cls.roots[k]):
            constants.append((k, l))
    width = 1 + len(constants)
    size = logs + 1
    zero_vector: Final[_Vec] = [_ZERO]*width
    coefficients: list[_LogVec] = []
    for k in range(cls.length):
        R: _LogVec = [list(zero_vector) for _ in range(size)]
        for l, value in cls.forcing.get(k, {}).items():
            if l >= size:
                raise ValueError("too many logarithms")
            R[l][0] = _tidy(value)
        for j in range(1, k + 1):
            if not op.exact and j >= len(op.polys):
                raise ValueError("the operator is not known to that order")
            P = op.P(j)
            if not P:
                continue
            shifted = _apply(_taylor_shift(P, _tidy(add(cls.base, Integer(k - j)))), coefficients[k - j])
            R = [[add(R[l][m], mul(Integer(-1), shifted[l][m])) for m in range(width)] for l in range(size)]
        R = [[_tidy(e) for e in row] for row in R]
        q = _taylor_shift(op.P(0), _tidy(add(cls.base, Integer(k))))
        mu = cls.roots.get(k, 0)
        c: _LogVec = [list(zero_vector) for _ in range(size)]
        if mu == 0:
            for l in range(size - 1, -1, -1):
                for m in range(width):
                    terms = [R[l][m]] + [mul(Integer(-1), q[i], c[l + i][m]) for i in range(1, len(q))
                                         if l + i < size]
                    c[l][m] = _quotient(_sum(terms), q[0])
        else:
            for l in range(size - mu, size):
                if any(not _is_zero(e) for e in R[l]):
                    raise ValueError("too many logarithms")
            for l in range(size - mu - 1, -1, -1):
                for m in range(width):
                    terms = [R[l][m]] + [mul(Integer(-1), q[i], c[l + i][m]) for i in range(mu + 1, len(q))
                                         if l + i < size]
                    c[l + mu][m] = _quotient(_sum(terms), q[mu])
            for l in range(mu):
                c[l][1 + constants.index((k, l))] = _ONE
        coefficients.append(c)
    return coefficients, constants


# ---------------------------------------------------------------------------
# the recurrence of the coefficients

class CoefficientRecurrence:
    """The recurrence ``sum_j coefficients[j] a(s - j) = g(s)`` of the
    coefficients ``a(s)`` of ``t**s`` in the series solutions (``t = x -
    x0``, ``1/x`` at ``oo``, ``-1/x`` at ``-oo``), with
    ``coefficients[j] = P_j(s - j)`` a polynomial in ``s``; ``g(s)`` is the
    coefficient of ``t**s`` in the right-hand side ``forcing`` of the
    equation in the form ``sum_j t**j P_j(theta) y = g(t)`` (zero for a
    homogeneous equation). The series of an exponent ``rho`` starts at
    ``a(rho)``; the coefficients of the logarithms satisfy the
    recurrences of the derivatives in ``s`` (see the module docstring).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.series_ode import series_solution
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> R = series_solution(y.diff(x, 2) - x*y, y)[0].recurrence
    >>> R
    CoefficientRecurrence(s*(s - 1)*a(s) - a(s - 3) = 0)
    >>> R.is_hypergeometric, R.ratio
    (True, 1/(s**2 - s))
    """

    def __init__(self, s: Symbol, coefficients: Sequence[Expr], forcing: Expr, t: Expr) -> None:
        self.s: Final[Symbol] = s
        self.coefficients: Final[tuple[Expr, ...]] = tuple(coefficients)
        self.forcing: Final[Expr] = forcing
        self.t: Final[Expr] = t

    @property
    def order(self) -> int:
        """The largest shift ``m``."""
        return len(self.coefficients) - 1

    @property
    def is_hypergeometric(self) -> bool:
        """Whether only ``a(s)`` and ``a(s - m)`` occur (``m`` the order):
        their ratio is a rational function of ``s``."""
        return self.order >= 1 and all(_is_zero(c) for c in self.coefficients[1:-1])

    @property
    def ratio(self) -> Optional[Expr]:
        """``a(s)/a(s - m)`` for a hypergeometric recurrence, ``None``
        otherwise."""
        if not self.is_hypergeometric:
            return None
        return _tidy(mul(Integer(-1), self.coefficients[-1], Pow(self.coefficients[0], Integer(-1)).doit()))

    def __repr__(self) -> str:
        from sympy_extras.core.function import Function as F
        a = F('a')
        terms = [mul(c, a(add(self.s, Integer(-j)))) for j, c in enumerate(self.coefficients) if not _is_zero(c)]
        from sympy_extras.polys.polytools import factor
        lhs = _sum([mul(factor(c), a(add(self.s, Integer(-j)))) for j, c in enumerate(self.coefficients)
                    if not _is_zero(c)]) if terms else _ZERO
        rhs: Expr = _ZERO if _is_zero(self.forcing) else Function('g')(self.s)
        return "CoefficientRecurrence(%s = %s)" % (lhs, rhs)


# ---------------------------------------------------------------------------
# the result

class SeriesSolution:
    """A solution of an ODE as a series at a point.

    Attributes
    ==========

    function : the unknown ``y(x)``
    point : the point ``x0`` (``oo`` or ``-oo`` for the point at infinity)
    kind : ``'ordinary'``, ``'regular singular'`` or ``'irregular singular'``
        (``'singular'`` for a nonlinear equation at a singular point)
    series : the series with its order term (a ``Piecewise`` of such when
        isolated values of the parameters have cases of their own)
    truncated : the series without its order terms
    constants : the constants ``C1, C2, ...`` which are left free
    basis : the basis series of a linear homogeneous equation, without
        the order term (empty for a nonlinear equation)
    particular : the particular series of a linear inhomogeneous
        equation (``0`` for a homogeneous one), without the order term
    exponents : the exponents at the point with their multiplicities (the
        roots of the indicial polynomial; empty for a nonlinear equation)
    recurrence : the recurrence of the coefficients (polynomial
        coefficients only), ``None`` otherwise
    closed_form() : the general solution summed, when every series sums
        (two-term recurrences: hypergeometric functions; terminating
        series), checked numerically; ``None`` otherwise (computed when it
        is first asked for)
    complete : whether the series has as many constants as the order (not
        at an irregular singular point, nor when the exponents are not
        all found, nor for the power series solutions of a nonlinear
        equation at a singular point with fewer constants)
    """

    def __init__(self, function: AppliedUndef, point: Expr, kind: PointKind, series: Expr, truncated: Expr,
                 constants: Sequence[Symbol], basis: Sequence[Expr], particular: Expr,
                 exponents: Sequence[tuple[Expr, int]], recurrence: Optional[CoefficientRecurrence],
                 summer: Optional[Callable[[], Optional[Expr]]], complete: bool) -> None:
        self.function: Final[AppliedUndef] = function
        self.point: Final[Expr] = point
        self.kind: Final[PointKind] = kind
        self.series: Final[Expr] = series
        self.truncated: Final[Expr] = truncated
        self.constants: Final[tuple[Symbol, ...]] = tuple(constants)
        self.basis: Final[tuple[Expr, ...]] = tuple(basis)
        self.particular: Final[Expr] = particular
        self.exponents: Final[tuple[tuple[Expr, int], ...]] = tuple(exponents)
        self.recurrence: Final[Optional[CoefficientRecurrence]] = recurrence
        self._summer: Final[Optional[Callable[[], Optional[Expr]]]] = summer
        self._closed_cache: Optional[tuple[Optional[Expr]]] = None
        self.complete: Final[bool] = complete

    def closed_form(self) -> Optional[Expr]:
        """The general solution summed (see the module docstring), ``None``
        when a series does not sum or the sum is not checked."""
        if self._closed_cache is None:
            self._closed_cache = (None if self._summer is None else self._summer(),)
        return self._closed_cache[0]

    @property
    def equation(self) -> Eq:
        """``Eq(y(x), series)``."""
        return Eq(self.function, self.series)

    def __repr__(self) -> str:
        return "SeriesSolution(%s)" % (self.equation,)


# ---------------------------------------------------------------------------
# the public functions

def classify_point(equation: Basic, f: AppliedUndef, x0: ExprLike = 0) -> PointKind:
    """The kind of the point ``x0`` for a linear equation: ``'ordinary'``,
    ``'regular singular'`` or ``'irregular singular'``; ``ValueError`` for
    a nonlinear equation or coefficients with no Laurent series there.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, oo
    >>> from sympy_extras.solvers.series_ode import classify_point
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> bessel = x**2*y.diff(x, 2) + x*y.diff(x) + x**2*y
    >>> classify_point(bessel, y, 1), classify_point(bessel, y, 0), classify_point(bessel, y, oo)
    ('ordinary', 'regular singular', 'irregular singular')
    """
    from .dsolve import linear_coefficients
    e = _as_zero(equation)
    x = _variable(f)
    r = _order_of(e, f, x)
    if r == 0:
        raise ValueError("%s is no differential equation in %s" % (equation, f))
    chart = _Chart(x, to_expr(x0))
    moved, u = _in_t(e, f, chart, r)
    parts = linear_coefficients(moved, u)
    if parts is None:
        raise ValueError("%s is not linear in %s" % (equation, f))
    a, b = parts
    op = _exact_theta_form(a, b, chart.t) or _series_theta_form(a, b, chart.t, r + 1)
    if op is None:
        raise ValueError("the coefficients of %s have no Laurent series at %s" % (equation, x0))
    return op.kind()


def series_solution(equation: Basic, f: AppliedUndef, x0: Optional[ExprLike] = None, n: int = 6,
                    ics: Optional[InitialValues] = None, special_values: bool = True) -> list[SeriesSolution]:
    """Series solutions of an ordinary differential equation at ``x0``
    (see the module docstring): for a linear equation the general solution
    at an ordinary, regular singular or irregular singular point (Taylor
    and Frobenius series, with logarithms), for a nonlinear one the Taylor
    series at an ordinary point, one for each branch of the highest
    derivative, and its power series solutions at a singular point. The series have the terms below ``(x - x0)**n`` (relative
    to the least exponent, see the module docstring); an empty list when
    no series is found.

    Parameters
    ==========

    equation : an equation or an expression equal to zero
    f : the unknown function ``y(x)``
    x0 : the point (a number, a parameter, ``oo``, ``-oo``); the point of
        the initial values when they are given, else ``0``
    n : the order of the truncation
    ics : initial values ``{y(x0): v0, y(x).diff(x).subs(x, x0): v1, ...}``
        at an ordinary point, or at a singular point where the solutions
        are power series (``ValueError`` otherwise, and when a value
        contradicts the equation); the constants of the values not given
        stay
    special_values : with parameters, the isolated values at which the
        series is undefined or no longer general get cases of their own

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Integer, oo, Rational
    >>> from sympy_extras.solvers.series_ode import series_solution
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> series_solution(y.diff(x, 2) - x*y, y, n=7)[0].series
    C2*(x**4/12 + x) + C1*(x**6/180 + x**3/6 + 1) + O(x**7)

    Legendre's equation at the regular singular point ``x = 1``, and at
    infinity:

    >>> legendre = (1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + 2*y
    >>> s, = series_solution(legendre, y, 1, n=3)
    >>> s.kind, s.basis[0]
    ('regular singular', x)
    >>> s, = series_solution(legendre, y, oo, n=4)
    >>> s.exponents
    ((-1, 1), (2, 1))
    >>> s.basis
    (x, x**(-2))

    Initial values at an ordinary point:

    >>> s, = series_solution(y.diff(x, 2) + y, y, ics={y.func(Integer(0)): Integer(1),
    ...                      y.diff(x).subs(x, Integer(0)): Integer(0)})
    >>> s.series, s.closed_form()
    (1 - x**2/2 + x**4/24 + O(x**6), cos(x))

    The Taylor series of a nonlinear equation by the equation:

    >>> series_solution(y.diff(x) - x - y**2, y, n=4)[0].series
    x**2*(C1**3 + 1/2) + x**3*(C1**4 + C1/3) + C1 + C1**2*x + O(x**4)

    The Lane-Emden equation of index 5 at its singular point, where the
    solutions finite at ``0`` are power series in one constant:

    >>> lane_emden = y.diff(x, 2) + 2*y.diff(x)/x + y**5
    >>> s, = series_solution(lane_emden, y, ics={y.func(Integer(0)): Integer(1)})
    >>> s.kind, s.series
    ('singular', 1 - x**2/6 + x**4/24 + O(x**6))
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError("the order n must be a positive integer")
    e = _as_zero(equation)
    x = _variable(f)
    r = _order_of(e, f, x)
    if r == 0:
        raise ValueError("%s is no differential equation in %s" % (equation, f))
    point, values = _initial_values(ics, f, x, r)
    if x0 is None:
        x0e: Expr = point if point is not None else _ZERO
    else:
        x0e = to_expr(x0)
        if point is not None and _tidy(add(point, mul(Integer(-1), x0e))) != _ZERO:
            raise ValueError("the initial values are given at %s, not at %s" % (point, x0e))
    if values and x0e.has(oo, -oo):
        raise ValueError("initial values are taken at a finite ordinary point")
    from .dsolve import _symbols
    taken = _symbols(e) | _symbols(x0e)
    for v in values.values():
        taken |= _symbols(v)
    chart = _Chart(x, x0e)
    moved, u = _in_t(e, f, chart, r)
    from .dsolve import linear_coefficients
    parts = linear_coefficients(moved, u)
    found: list[SeriesSolution] = []
    if parts is not None:
        linear = _linear_series(e, parts[0], parts[1], f, chart, n, taken)
        if linear is not None:
            found = [linear]
    if parts is None or not found:
        found = _taylor_series(moved, u, f, chart, r, n, taken)
    if values:
        found = [_with_initial_values(s, values, n) for s in found]
    elif special_values and found and found[0].basis:
        found = [_with_cases(s, e, f, x0e, n) for s in found]
    return found


def _initial_values(ics: Optional[InitialValues], f: AppliedUndef, x: Symbol, r: int
                    ) -> tuple[Optional[Expr], dict[int, Expr]]:
    """The point of the initial values and ``{i: y^(i)(x0)}``."""
    if not ics:
        return None, {}
    point: Optional[Expr] = None
    values: dict[int, Expr] = {}
    for key, value in ics.items():
        if isinstance(key, Subs) and len(key.variables) == 1 and key.variables[0] == x:
            inner = key.expr
            if not isinstance(inner, Derivative) or inner.expr != f:
                raise ValueError("%s is no initial value of %s" % (key, f))
            i = sum(int(count) for v, count in inner.variable_count if v == x)
            at = key.point[0]
        elif isinstance(key, AppliedUndef) and key.func == f.func and len(key.args) == 1:
            i = 0
            at = key.args[0]
        else:
            raise ValueError("%s is no initial value of %s" % (key, f))
        if not isinstance(at, Expr):
            raise ValueError("%s is no initial value of %s" % (key, f))
        if i >= r:
            raise ValueError("the initial value %s is of a derivative of order %d or more" % (key, r))
        if point is not None and _tidy(add(point, mul(Integer(-1), at))) != _ZERO:
            raise ValueError("the initial values are given at several points")
        point = at
        values[i] = to_expr(value)
    return point, values


def _with_initial_values(s: SeriesSolution, values: dict[int, Expr], n: int) -> SeriesSolution:
    """The constants ``C_(i+1) = y^(i)(x0)/i!`` of the given values
    substituted; at a singular point where the solution is a power series
    (a nonlinear equation), the coefficient of ``t**i`` is set to
    ``y^(i)(x0)/i!``: a constant takes the value, a coefficient which the
    equation fixes must agree with it."""
    rule: dict[Basic, Basic] = {}
    if s.kind == 'ordinary':
        for i, v in values.items():
            rule[s.constants[i]] = _tidy(mul(v, Rational(1, factorial(i))))
    else:
        chart = _Chart(_variable(s.function), s.point)
        coefficients = _laurent(_replaced(s.truncated, {chart.x: chart.x_of_t()}), chart.t, n)
        if coefficients is None or any(k < 0 for k in coefficients) or max(values) >= n:
            raise ValueError("initial values are taken at an ordinary point or where the solutions are power "
                             "series, %s is %s" % (s.point, s.kind))
        for i, v in values.items():
            c = coefficients.get(i, _ZERO)
            wanted = _tidy(mul(v, Rational(1, factorial(i))))
            if isinstance(c, Symbol) and c in s.constants:
                rule[c] = wanted
            elif not (c.free_symbols & set(s.constants)) and _is_zero(_tidy(add(c, mul(Integer(-1), wanted)))):
                continue
            else:
                raise ValueError("the initial value of the derivative of order %d is %s at the singular point %s"
                                 % (i, c, s.point))
    left = [c for c in s.constants if c not in rule]

    def summer() -> Optional[Expr]:
        closed = s.closed_form()
        return None if closed is None else _replaced(closed, rule)

    return SeriesSolution(s.function, s.point, s.kind, _replaced(s.series, rule), _replaced(s.truncated, rule),
                          left, s.basis, s.particular, s.exponents, s.recurrence, summer, s.complete)


# ---------------------------------------------------------------------------
# linear equations

def _linear_series(equation: Expr, a: list[Expr], b: Expr, f: AppliedUndef, chart: _Chart, n: int,
                   taken: set[Symbol]) -> Optional[SeriesSolution]:
    from .dsolve import _constants
    t = chart.t
    r = len(a) - 1
    op = _exact_theta_form(a, b, t)
    if op is None:
        op = _series_theta_form(a, b, t, n + r)
        if op is None:
            return None
    P0 = _trimmed(op.P(0))
    if not P0:
        return None
    kind = op.kind()
    theta = Dummy('theta')
    if kind == 'ordinary':
        roots: dict[Expr, int] = {Integer(i): 1 for i in range(r)}
    else:
        roots = _found_roots(_dense_expr(P0, theta), theta)
    complete = sum(roots.values()) == r
    # the classes of the exponents and of the forcing terms (the lowest
    # forcing terms first, all of them once the lengths are known)
    forcing_terms: list[_Term] = []
    if not _is_zero(op.forcing):
        found = _series_terms(op.forcing, t, n + r + 2)
        if found is None:
            return None
        forcing_terms = [(e, l, c) for e, l, c in found if not _is_zero(c)]
    try:
        classes = _classes(roots, forcing_terms)
    except ValueError:
        return None
    if not classes:
        return None
    absolute, N = _lengths(classes, n)
    if not op.exact:
        needed = max(c.length for c in classes)
        if needed > len(op.polys):
            op = _series_theta_form(a, b, t, needed + r)
            if op is None or needed > len(op.polys):
                return None
    if forcing_terms:
        found = _series_terms(op.forcing, t, max(_class_top(c) for c in classes) + 2)
        if found is None:
            return None
        try:
            _refill_forcing(classes, [(e, l, c) for e, l, c in found if not _is_zero(c)])
        except ValueError:
            return None
    # the coefficients
    computed: list[_Computed] = []
    for cls in classes:
        top_forcing_log = max((max(v) for v in cls.forcing.values() if v), default=-1)
        try:
            coefficients, constants = _class_coefficients(op, cls, cls.multiplicity() + top_forcing_log + 2)
        except ValueError:
            return None
        computed.append(_Computed(cls, coefficients, constants))
    symbols = _constants(taken, sum(len(c.constants) for c in computed))
    # the series
    basis: list[Expr] = []
    used: list[Symbol] = []
    particular_parts: list[Expr] = []
    pieces: list[Expr] = []
    logs = 0
    for c in computed:
        mine = symbols[len(used):len(used) + len(c.constants)]
        used.extend(mine)
        c.symbols = mine
        class_logs = _top_log(c.coefficients)
        logs = max(logs, class_logs)
        columns = [_column(c.coefficients, m) for m in range(len(c.constants) + 1)]
        for column in columns[1:]:
            basis.append(_display(c.cls.base, column, chart))
        if columns[0]:
            particular_parts.append(_display(c.cls.base, columns[0], chart))
        if not absolute:
            inner = [mul(C, _relative(column, chart)) for C, column in zip(mine, columns[1:])]
            if columns[0]:
                inner.append(_relative(columns[0], chart))
            pieces.append(mul(chart.power(c.cls.base), add(_sum(inner), chart.order(Integer(c.cls.length),
                                                                                       class_logs))))
    particular = _sum(particular_parts)
    truncated = add(_sum([mul(C, e) for C, e in zip(used, basis)]), particular)
    if absolute:
        series = add(truncated, chart.order(N, logs))
    else:
        series = _sum(pieces)
    exponents = sorted(roots.items(), key=lambda item: _sort_key(item[0]))
    recurrence = _recurrence(op, chart) if op.exact else None
    summer = _summer(equation, op, computed, roots, chart, f) \
        if op.exact and not logs and kind != 'irregular singular' else None
    return SeriesSolution(f, chart.x0, kind, series, truncated, used, basis, particular, exponents, recurrence,
                          summer, complete and kind != 'irregular singular')


class _Computed:
    """The coefficients of a class of exponents, its constants (offset,
    power of the logarithm) and their symbols."""

    def __init__(self, cls: _Class, coefficients: list[_LogVec], constants: list[tuple[int, int]]) -> None:
        self.cls: Final[_Class] = cls
        self.coefficients: Final[list[_LogVec]] = coefficients
        self.constants: Final[list[tuple[int, int]]] = constants
        self.symbols: list[Symbol] = []


def _sort_key(e: Expr) -> tuple[int, float, str]:
    value = _real_number(e)
    if value is None:
        return (1, 0.0, str(e))
    return (0, value, str(e))


def _found_roots(p: Expr, theta: Symbol) -> dict[Expr, int]:
    from .kovacic import _roots
    try:
        found = _roots(p, theta)
    except _FAILURES:
        return {}
    result: dict[Expr, int] = {}
    for root, m in found.items():
        value = _tidy(root)
        result[value] = result.get(value, 0) + m
    return result


def _class_top(cls: _Class) -> int:
    """An integer above the real part of the last exponent computed."""
    value = _real_number(cls.base)
    if value is None:
        return cls.length + 1
    return int(value) + cls.length + 1


def _refill_forcing(classes: list[_Class], forcing: list[_Term]) -> None:
    for c in classes:
        c.forcing = {}
    for exponent, logs, coefficient in forcing:
        for c in classes:
            d = _integer_difference(exponent, c.base)
            if d is not None:
                if d < 0:
                    raise ValueError("a forcing term below the class")
                if d < c.length:
                    slot = c.forcing.setdefault(d, {})
                    slot[logs] = add(slot.get(logs, _ZERO), mul(Integer(factorial(logs)), coefficient))
                break
        else:
            raise ValueError("a forcing term of a class not seen")


def _lengths(classes: list[_Class], n: int) -> tuple[bool, Expr]:
    """The number of terms of each class; whether the truncation is
    absolute (real exponents) and its order ``N``."""
    values = [_real_number(c.base) for c in classes]
    reals = [v for v in values if v is not None]
    if len(reals) == len(values):
        lowest = classes[reals.index(min(reals))].base
        N: Expr = _tidy(add(lowest, Integer(n)))
        bound = min(reals) + n
        for c, v in zip(classes, reals):
            if v + c.last_root() + 1 > bound:
                bound = v + c.last_root() + 1
                N = _tidy(add(c.base, Integer(c.last_root() + 1)))
        for c, v in zip(classes, reals):
            span = bound - v
            k = int(span)
            if k < span - 1e-9:
                k += 1
            c.length = max(k, 0)
        return True, N
    for c in classes:
        c.length = max(n, c.last_root() + 1)
    return False, Integer(n)


def _top_log(coefficients: list[_LogVec]) -> int:
    top = 0
    for c in coefficients:
        for l, vector in enumerate(c):
            if any(not _is_zero(e) for e in vector):
                top = max(top, l)
    return top


#: a series of a class: for each power ``l`` of ``log(t)``, the coefficients
#: of ``t**k log(t)**l`` (the power ``t**base`` of the class left out)
_Column = dict[int, dict[int, Expr]]


def _column(coefficients: list[_LogVec], m: int) -> _Column:
    column: _Column = {}
    for k, c in enumerate(coefficients):
        for l, vector in enumerate(c):
            if not _is_zero(vector[m]):
                column.setdefault(l, {})[k] = _factored(_tidy(mul(vector[m], Rational(1, factorial(l)))))
    return column


def _factored(c: Expr) -> Expr:
    """A coefficient with parameters with its numerator and denominator
    factored, for display."""
    if not c.free_symbols:
        return c
    from sympy_extras.polys.polytools import factor
    try:
        return factor(c)
    except _FAILURES:
        return c


def _polynomial_part(part: dict[int, Expr], chart: _Chart, shift: int) -> Expr:
    return _sum([mul(c, chart.power(Integer(k - shift))) for k, c in sorted(part.items())])


def _display(base: Expr, column: _Column, chart: _Chart) -> Expr:
    """``t**base`` times the column in ``x``: the powers expanded when
    ``base`` is an integer, the least power taken out otherwise, the
    terms collected by the powers of the logarithm."""
    if not column:
        return _ZERO
    log_t = chart.log_t()
    integral = isinstance(base, Integer)
    low = min(min(part) for part in column.values())
    lead = _ZERO if integral else _tidy(add(base, Integer(low)))
    terms: list[Expr] = []
    for l in sorted(column):
        part = column[l]
        if integral:
            polynomial = _polynomial_part(part, chart, -int(base))
        else:
            polynomial = _polynomial_part(part, chart, low)
        terms.append(mul(polynomial, Pow(log_t, Integer(l)).doit()) if l else polynomial)
    whole = _sum(terms)
    return whole if integral else mul(chart.power(lead), whole)


def _relative(column: _Column, chart: _Chart) -> Expr:
    """The column in ``x`` without the power of the base of the class."""
    log_t = chart.log_t()
    terms: list[Expr] = []
    for l in sorted(column):
        polynomial = _polynomial_part(column[l], chart, 0)
        terms.append(mul(polynomial, Pow(log_t, Integer(l)).doit()) if l else polynomial)
    return _sum(terms)


def _recurrence(op: _ThetaForm, chart: _Chart) -> CoefficientRecurrence:
    s = Symbol('s')
    coefficients = [_tidy(_dense_expr(_taylor_shift(op.P(j), Integer(-j)), s)) for j in range(len(op.polys))]
    while len(coefficients) > 1 and _is_zero(coefficients[-1]):
        coefficients.pop()
    return CoefficientRecurrence(s, coefficients, op.forcing, chart.t_of_x())


# ---------------------------------------------------------------------------
# closed forms

def _summer(equation: Expr, op: _ThetaForm, computed: list[_Computed], roots: dict[Expr, int], chart: _Chart,
            f: AppliedUndef) -> Callable[[], Optional[Expr]]:
    return lambda: _closed_form(equation, op, computed, roots, chart, f)


def _closed_form(equation: Expr, op: _ThetaForm, computed: list[_Computed], roots: dict[Expr, int],
                 chart: _Chart, f: AppliedUndef) -> Optional[Expr]:
    """The general solution summed: each series terminating, or
    hypergeometric for a two-term recurrence; ``None`` otherwise or when
    the sum is not checked."""
    m = len(op.polys) - 1
    while m > 0 and not _trimmed(op.P(m)):
        m -= 1
    if m < 1:
        return None
    two_terms = all(not _trimmed(op.P(j)) for j in range(1, m))
    forcing_terms: list[_Term] = []
    if not _is_zero(op.forcing):
        found = _terms(op.forcing, chart.t)
        if found is None:
            return None
        forcing_terms = found
    parts: list[Expr] = []
    summed: list[tuple[Expr, Expr]] = []
    for c in computed:
        cls = c.cls
        start = cls.last_root()
        for exponent, _, _ in forcing_terms:
            d = _integer_difference(exponent, cls.base)
            if d is not None:
                start = max(start, d)
        for column in range(len(c.constants) + 1):
            values = _column(c.coefficients, column)
            if not values:
                continue
            ends = _terminates(c.coefficients, column, start, m)
            if ends:
                total = _display(cls.base, values, chart)
            elif column == 0 or not two_terms:
                return None
            else:
                offset, _ = c.constants[column - 1]
                hypergeometric = _hypergeometric(op, m, _tidy(add(cls.base, Integer(offset))), roots, chart, summed)
                if hypergeometric is None:
                    return None
                total = hypergeometric
            parts.append(total if column == 0 else mul(c.symbols[column - 1], total))
    closed = _sum(parts)
    if not _checked(closed, equation, f, summed):
        return None
    return closed


def _terminates(coefficients: list[_LogVec], column: int, start: int, m: int) -> bool:
    """Whether the series of a column terminates within the terms
    computed: ``m`` zero coefficients in a row after the last exponent of
    the class and the last forcing term (``start``), and none nonzero
    after them."""
    length = len(coefficients)

    def zero(k: int) -> bool:
        return all(_is_zero(vector[column]) for vector in coefficients[k])

    for k0 in range(max(start + 1, 0), length - m + 1):
        if all(zero(k) for k in range(k0, k0 + m)):
            return all(zero(k) for k in range(k0, length))
    return False


def _hypergeometric(op: _ThetaForm, m: int, rho: Expr, roots: dict[Expr, int], chart: _Chart,
                    summed: list[tuple[Expr, Expr]]) -> Optional[Expr]:
    """``t**rho pFq(a; b; z t**m)``, the series of the exponent ``rho``
    of a two-term recurrence (``None`` when an exponent is further on the
    lattice of ``rho``, or the roots of ``P_m`` are not all found)."""
    from sympy_extras.functions.special.hyper import hyper
    theta = Dummy('theta')
    Pm = _trimmed(op.P(m))
    P0 = _trimmed(op.P(0))
    alphas = _found_roots(_dense_expr(Pm, theta), theta) if len(Pm) > 1 else {}
    if sum(alphas.values()) != len(Pm) - 1 or sum(roots.values()) != len(P0) - 1:
        return None
    numerator: list[Expr] = []
    for alpha, k in alphas.items():
        numerator.extend([_tidy(mul(add(rho, mul(Integer(-1), alpha)), Rational(1, m)))]*k)
    denominator: list[Expr] = []
    removed = False
    for beta, k in roots.items():
        count = k
        if not removed and _tidy(add(beta, mul(Integer(-1), rho))) == _ZERO:
            count -= 1
            removed = True
        b = _tidy(add(_ONE, mul(add(rho, mul(Integer(-1), beta)), Rational(1, m))))
        if count and isinstance(b, Integer) and int(b) <= 0:
            return None
        denominator.extend([b]*count)
    if not removed:
        return None
    # a parameter in both lists cancels
    for p in list(numerator):
        if p in denominator:
            numerator.remove(p)
            denominator.remove(p)
    z = _tidy(mul(Integer(-1), Pm[-1], Pow(P0[-1], Integer(-1)).doit(),
                  Pow(Integer(m), Integer(len(Pm) - len(P0))).doit()))
    term = hyper(numerator, denominator, mul(z, chart.power(Integer(m))))
    expanded = _expanded_hyper(term)
    summed.append((term, expanded))
    return mul(chart.power(rho), expanded)


def _expanded_hyper(term: Expr) -> Expr:
    """``hyperexpand`` of a hypergeometric function, kept as it is when
    the expansion has polar numbers or takes too long."""
    from sympy_extras.functions.elementary.complexes import unpolarify
    from sympy_extras.functions.elementary.exponential import ExpPolar
    from sympy_extras.functions.special.hyper import Hyper
    from sympy_extras.simplify.hyperexpand import hyperexpand
    limit = settings.timeout
    found = attempt(lambda: hyperexpand(term), None if limit is None else limit/4, native=True)
    if found is None:
        return term
    found = unpolarify(found)
    if found.has(ExpPolar) or found.has(Hyper):
        return term
    return found


def _checked(closed: Expr, equation: Expr, f: AppliedUndef, summed: Sequence[tuple[Expr, Expr]]) -> bool:
    """Whether the sum solves the equation and each hypergeometric
    function has the value of its expansion, both negligible at sample
    points (with values of the constants and the parameters; the
    numerical checks of :data:`~sympy_extras.settings.settings`): the sum
    is a theorem once the parameters are right, the check guards the
    expansions. Without numerical checks the sum is not checked."""
    if not settings.numerical_checks:
        return True
    from ._special_values import _vanishes_numerically
    x = _variable(f)

    def verdict() -> bool:
        for term, expanded in summed:
            if term != expanded and not _vanishes_numerically(add(term, mul(Integer(-1), expanded)), x):
                return False
        residual = equation.subs(f, closed).doit()
        return not residual.has(Derivative) and _vanishes_numerically(residual, x)

    limit = settings.timeout
    found = attempt(verdict, limit, native=True)
    return found is True


# ---------------------------------------------------------------------------
# the cases of the parameters

def _without_orders(e: Expr) -> Expr:
    rule: dict[Basic, Basic] = {o: _ZERO for o in e.atoms(Order)}
    return _replaced(e, rule) if rule else e


def _with_cases(s: SeriesSolution, equation: Expr, f: AppliedUndef, x0: Expr, n: int) -> SeriesSolution:
    """The isolated values of the parameters at which the series is
    undefined or no longer general, with cases of their own."""
    from sympy_extras._special_values import Point, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    from sympy_extras.core.logic import Boolean
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from .dsolve import _symbols
    x = _variable(f)
    parameters = sorted((_symbols(equation) | _symbols(x0)) - {x}, key=lambda p: p.name)
    if not parameters:
        return s
    generic = s.truncated
    differences: list[Expr] = []
    exponents = [rho for rho, _ in s.exponents]
    for i in range(len(exponents)):
        for j in range(i + 1, len(exponents)):
            d = _tidy(add(exponents[i], mul(Integer(-1), exponents[j])))
            if d.free_symbols:
                differences.append(d)

    def degenerate(e: Expr) -> list[Expr]:
        return differences

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        rule: dict[Basic, Basic] = {k: v for k, v in point.items()}
        solutions = series_solution(_replaced(equation, rule), f, _replaced(x0, rule), n)
        if len(solutions) != 1 or len(solutions[0].constants) != len(s.constants):
            return None
        return solutions[0].series

    def defined(point: Point) -> bool:
        at = _replaced(equation, {k: v for k, v in point.items()})
        return not _undefined(at) and _order_of(at, f, x) == _order_of(equation, f, x)

    cased = attempt(lambda: with_special_values(generic, parameters, None, compute, defined, degenerate=degenerate,
                                                max_points=_MAX_POINTS),
                    settings.timeout, native=True)
    if cased is None or not isinstance(cased, Piecewise):
        return s
    branches: list[tuple[Expr, Boolean]] = []
    for pair in cased.args:
        value, condition = pair.args
        if not isinstance(value, Expr) or not isinstance(condition, Boolean):
            return s
        if value == generic:
            value = s.series
        branches.append((value, condition))
    series = piecewise(*branches)
    return SeriesSolution(s.function, s.point, s.kind, series, _without_orders(series), s.constants, s.basis,
                          s.particular, s.exponents, s.recurrence, s._summer, s.complete)


# ---------------------------------------------------------------------------
# nonlinear equations: Taylor series by the equation

def _taylor_series(e: Expr, u: AppliedUndef, f: AppliedUndef, chart: _Chart, r: int, n: int, taken: set[Symbol]
                   ) -> list[SeriesSolution]:
    from .dsolve import _constants
    t = chart.t
    jets: list[Symbol] = [Dummy('u%d' % i) for i in range(r + 1)]
    rule: dict[Basic, Basic] = {}
    for i in range(r, 0, -1):
        rule[u.diff(t, i)] = jets[i]
    rule[u] = jets[0]
    flat = _replaced(e, rule)
    if flat.has(u) or flat.has(Derivative):
        return []
    branches = _highest(flat, jets[r])
    if not branches:
        return []
    constants = _constants(taken, r)
    found: list[SeriesSolution] = []
    N = max(n, r)
    for F in branches:
        terms = _taylor_terms(F, t, jets, constants, N)
        kind: PointKind = 'ordinary'
        used = constants
        if terms is None:
            # a singular point: the power series solutions, if any, by
            # undetermined coefficients
            undetermined = _undetermined_terms(add(jets[r], mul(Integer(-1), F)), t, jets, constants, n)
            if undetermined is None:
                continue
            terms, used = undetermined
            kind = 'singular'
        series = add(_sum([mul(c, chart.power(Integer(k))) for k, c in enumerate(terms)]),
                     chart.order(Integer(len(terms)), 0))
        found.append(SeriesSolution(f, chart.x0, kind, series, _without_orders(series), used, [], _ZERO,
                                    [], None, None, len(used) == r))
    return found


def _undetermined_terms(E: Expr, t: Symbol, jets: list[Symbol], constants: list[Symbol], n: int
                        ) -> Optional[tuple[list[Expr], list[Symbol]]]:
    """The power series solutions ``sum c_k t**k`` of ``E(t, u, ..., u^(r))
    = 0`` at a singular point, below ``t**n``, the coefficients found one
    by one: with ``s`` the shift of the linearised equation (the least
    ``v(dE/du^(i)) - i`` at ``u = c_0`` is ``-s``), the coefficient of
    ``t**(k - s)`` in ``E(P + c t**k)``, ``P`` the terms found, is ``a +
    I(k) c`` with ``I`` the indicial polynomial of the linearised
    equation: ``c_k = -a/I(k)``, or a new constant when both vanish (the
    leading coefficient ``c_0`` when ``E(c_0)`` vanishes to that order
    for every ``c_0``); ``None`` when ``a`` does not vanish with
    ``I(k)`` (a logarithm, no power series) or the shapes are not met."""
    r = len(jets) - 1
    c = Dummy('c')
    at: dict[Basic, Basic] = {jets[0]: c}
    for i in range(1, r + 1):
        at[jets[i]] = _ZERO
    shifts: list[int] = []
    for i in range(r + 1):
        derivative = _replaced(diff(E, jets[i]), at)
        if _is_zero(derivative):
            continue
        found = _laurent(derivative, t, n + r + 2)
        if not found:
            return None
        shifts.append(min(found) - i)
    if not shifts:
        return None
    s = -min(shifts)
    terms: list[Expr] = []
    used: list[Symbol] = []
    for k in range(n):
        trial = _sum([mul(v, Pow(t, Integer(j)).doit()) for j, v in enumerate(terms)] + [mul(c, Pow(t, Integer(k)).doit())])
        rule: dict[Basic, Basic] = {}
        derivative = trial
        for i in range(r + 1):
            rule[jets[i]] = derivative
            derivative = diff(derivative, t)
        residual = _replaced(E, rule)
        expansion = _laurent(residual, t, k - s + 1)
        if expansion is None:
            return None
        if any(e < k - s and not _is_zero(v) for e, v in expansion.items()):
            return None
        leading = expansion.get(k - s, _ZERO)
        from .kovacic import _coefficients
        try:
            polynomial = _coefficients(leading, c)
        except ValueError:
            return None
        if all(_is_zero(_tidy(v)) for v in polynomial.values()):
            if len(used) == len(constants):
                return None
            used.append(constants[len(used)])
            terms.append(used[-1])
            continue
        if k == 0 or max(polynomial) != 1:
            return None
        terms.append(_tidy(mul(Integer(-1), polynomial.get(0, _ZERO), Pow(polynomial[1], Integer(-1)).doit())))
    if not used:
        return None
    return terms, used


def _highest(e: Expr, p: Symbol) -> list[Expr]:
    """The branches of the highest derivative ``p`` solved from ``e = 0``."""
    from .kovacic import _coefficients
    try:
        coefficients = _coefficients(e, p)
    except ValueError:
        return []
    if not coefficients or max(coefficients) == 0:
        return []
    degree = max(coefficients)
    if degree == 1:
        return [_tidy(mul(Integer(-1), coefficients.get(0, _ZERO), Pow(coefficients[1], Integer(-1)).doit()))]
    found = _found_roots(_sum([mul(c, Pow(p, Integer(k)).doit()) for k, c in coefficients.items()]), p)
    return list(found)


def _taylor_terms(F: Expr, t: Symbol, jets: list[Symbol], constants: list[Symbol], N: int) -> Optional[list[Expr]]:
    """The Taylor coefficients below ``t**N`` of the solution of
    ``u^(r) = F(t, u, ..., u^(r-1))`` with ``u^(i)(0) = i! C_(i+1)``."""
    r = len(jets) - 1
    at: dict[Basic, Basic] = {t: _ZERO}
    for i in range(r):
        at[jets[i]] = mul(Integer(factorial(i)), constants[i])
    terms: list[Expr] = list(constants[:min(r, N)])
    G = F
    for k in range(r, N):
        value = _replaced(G, at)
        value = _tidy(value)
        if _undefined(value):
            return None
        terms.append(_tidy(mul(value, Rational(1, factorial(k)))))
        if k + 1 < N:
            # the total derivative along the equation
            parts: list[Expr] = [diff(G, t)]
            for i in range(r - 1):
                parts.append(mul(jets[i + 1], diff(G, jets[i])))
            parts.append(mul(F, diff(G, jets[r - 1])))
            G = _sum(parts)
    return terms
