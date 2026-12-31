"""Limits of sequences (SymPy's ``sympy.series.limitseq``), on the typed
core: :func:`limit_seq`, :func:`difference_delta`, :func:`dominant`.

The algorithm follows Kauers [Kauers]_ as SymPy implements it: the limit
of the function of a real variable first; then the quotient of the
differences of numerator and denominator (Stolz–Cesàro), reduced to the
dominant terms, a few times over. A sequence with a power of a negative
number or a sine or cosine in the index is split into its even and odd
terms; two different limits give the accumulation bounds between them.
Not SymPy's: the oscillating terms with a simple form on the classes of
``n`` modulo a period, the density of the other oscillations
(:mod:`~sympy_extras.series.sequenceclasses`), the combinatorial numbers
(:mod:`~sympy_extras.series.sequencenumbers`), n-th roots by the quotients
of consecutive terms (Cauchy), and the sums over ranges which move with
``n`` (Riemann sums, poles inside the range).

This module is a typed port of SymPy's ``sympy/series/limitseq.py``; the
differences of sums, products and powers (SymPy's ``_eval_difference_delta``
methods of ``Add``, ``Mul``, ``Pow`` and ``Sum``) are spelled out in
:func:`difference_delta`. Nothing of SymPy is loaded.

Examples
========

>>> from sympy_extras.core import Symbol, oo
>>> from sympy_extras.functions import factorial, harmonic, log
>>> from sympy_extras.series.limitseq import limit_seq, difference_delta, dominant
>>> n = Symbol('n')
>>> limit_seq((5*n**3 + 3*n**2 + 4) / (3*n**3 + 4*n - 5), n)
5/3
>>> limit_seq((-1)**n, n), limit_seq(2**n/factorial(n), n)
(AccumBounds(-1, 1), 0)
>>> difference_delta(n*(n + 1), n), dominant(5*n**3 + 4*n**2 + n + 1, n)
(2*n + 2, 5*n**3)

References
==========

.. [Kauers] M. Kauers, Computing limits of sequences, ISSAC 2009.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/series/limitseq.py, sympy/core/add.py, sympy/core/mul.py,
# sympy/core/power.py, sympy/concrete/summations.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing; the _eval_difference_delta methods as one function;
# the rewriting of fibonacci in GoldenRatio written down; no Max/Min classes.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.coreerrors import PoleError
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.limits import Limit
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, Float, GoldenRatio, Infinity, Integer, NaN, NegativeInfinity,
                                       Rational, number_from_fraction, pi)
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Factorial, FallingFactorial, RisingFactorial, Subfactorial
from sympy_extras.functions.combinatorial.numbers import Fibonacci
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.functions.elementary.miscellaneous import max_, min_
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan, cos, cot, csc, sec, sin, tan
from sympy_extras.functions.special.gamma_functions import Gamma
from sympy_extras._numeric import reliable_value
from sympy_extras.concrete.fouriersums import Wave, alternating_sign, waves_of_product
from sympy_extras._timeout import Deadline, TimeLimitExceeded, attempt, time_limit
from sympy_extras.settings import settings
from sympy_extras.series.sequences import RecursiveSeq

__all__ = ['difference_delta', 'dominant', 'limit_seq']

ZERO: Final[Expr] = Integer(0)
ONE_: Final[Expr] = Integer(1)


def _has_sum(e: Basic) -> bool:
    from sympy_extras.concrete.expr_with_limits import Sum
    return e.has(Sum)


# PORTED FROM SYMPY: sympy/series/limitseq.py:difference_delta
def difference_delta(expr: ExprLike, n: Symbol, step: ExprLike = 1) -> Expr:
    """The difference operator: ``expr(n + step) - expr(n)``, termwise on
    sums, by the product rule of differences on products, as a multiple
    of ``expr`` for a power with the index in the exponent only, and over
    the new terms for a sum whose upper limit depends on ``n``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.series.limitseq import difference_delta
    >>> n = Symbol('n')
    >>> difference_delta(n*(n + 1), n), difference_delta(n*(n + 1), n, 2)
    (2*n + 2, 4*n + 6)
    """
    e = to_expr(expr)
    h = to_expr(step)
    if h.is_number is False or h.is_finite is False:
        raise ValueError("Step should be a finite number.")
    found = _difference_delta(e, n, h)
    if found is not None and found != 0:
        return found
    return as_expr(e.subs(n, n + h)) - e


def _difference_delta(e: Expr, n: Symbol, h: Expr) -> Optional[Expr]:
    """SymPy's ``_eval_difference_delta`` of the node, ``None`` when it has
    none."""
    from sympy_extras.concrete.expr_with_limits import Sum, sum_
    if isinstance(e, Add):
        # PORTED FROM SYMPY: sympy/core/add.py:Add._eval_difference_delta
        return add(*[difference_delta(a, n, h) for a in e.args if isinstance(a, Expr)])
    if isinstance(e, Mul):
        # PORTED FROM SYMPY: sympy/core/mul.py:Mul._eval_difference_delta
        factors = [a for a in e.args if isinstance(a, Expr)]
        first, rest = factors[0], mul(*factors[1:])
        return as_expr(first.subs(n, n + h))*difference_delta(rest, n, h) + difference_delta(first, n, h)*rest
    if isinstance(e, Pow):
        # PORTED FROM SYMPY: sympy/core/power.py:Pow._eval_difference_delta
        b, x = e.base, e.exp
        if x.has(n) and not b.has(n):
            shifted = as_expr(x.subs(n, n + h))
            return (b**(shifted - x) - 1)*e
        return None
    if isinstance(e, Sum):
        # PORTED FROM SYMPY: sympy/concrete/summations.py:Sum._eval_difference_delta
        # SymPy takes the new terms of the last limit only, with the summand at n: wrong when the
        # summand (an inner sum to n) or the lower limit depends on n too, as for
        # Sum(1/k, (k, 1, n), (m, 1, n)), which is n*harmonic(n) (sympy/sympy#31275, V213)
        limits = e.limits
        k, lower, upper = limits[-1]
        if k == n or lower.has(n):
            return None
        new_upper = as_expr(upper.subs(n, n + h))
        f = e.function if len(limits) == 1 else sum_(e.function, *limits[:-1])
        new_terms = as_expr(sum_(as_expr(f.subs(n, n + h)), (k, upper + 1, new_upper)).doit())
        if not f.has(n):
            return new_terms
        return new_terms + as_expr(sum_(difference_delta(f, n, h), (k, lower, upper)).doit())
    return None


# PORTED FROM SYMPY: sympy/series/limitseq.py:dominant
def dominant(expr: ExprLike, n: Symbol) -> Optional[Expr]:
    """The term of a sum which dominates every other one (``a`` dominates
    ``b`` when ``a/b`` tends to infinity), ``None`` when there is no
    single one.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.series.limitseq import dominant
    >>> n = Symbol('n')
    >>> dominant(5*n**3 + 4*n**2 + n + 1, n), dominant(2**n + n**5 + 2**n, n)
    (5*n**3, 2*2**n)
    >>> dominant(n**2 + 2*n + 1 + n**3*(1 - 1/n**3) - n**3, n) is None
    False
    """
    return _dominant(to_expr(expr), n, 0)


#: how deep :func:`dominant` and the limit of a sequence may call each other
_MAX_DEPTH = 3


def _dominant(expr: Expr, n: Symbol, depth: int) -> Optional[Expr]:
    terms = Add.make_args(expr.expand(func=True))
    term0 = terms[-1]
    comparable = [term0]
    for t in terms[:-1]:
        r = term0/t
        e = r.gammasimp(generic=True)
        if e == r:
            e = r.factor()
        lim = _limit_seq_of(e, n, 5, depth + 1)
        if lim is None:
            return None
        if lim.is_zero is True:
            term0 = t
            comparable = [term0]
        elif not isinstance(lim, (Infinity, NegativeInfinity)):
            comparable.append(t)
    if len(comparable) > 1:
        return None
    return term0


# PORTED FROM SYMPY: sympy/series/limitseq.py:_limit_inf
def _limit_inf(expr: Expr, n: Symbol) -> Optional[Expr]:
    try:
        found = Limit(expr, n, Infinity()).doit(deep=False)
    except (NotImplementedError, PoleError):
        return None
    # not SymPy's: a limit which stays is not found (it would leave with the dummy index of the caller)
    if found.has(Limit):
        return None
    # not SymPy's: the bounds of a function of a real variable are those of the sequence only when its
    # oscillations are dense at the integers (sin(pi*sqrt(n**2 + 1)) tends to 0, and AccumBounds(-1, 1) was
    # returned; n*sin(2*pi*E*n!) tends to 2*pi)
    if found.has(AccumBounds):
        from sympy_extras.series.sequenceclasses import dense_oscillations
        if not dense_oscillations(expr, n):
            return None
    return found


class _Sums:
    """The sums of an expression by their convergence: ``expr`` with every
    convergent ``Sum(f(k), (k, a, u(n)))`` (``u`` tending to infinity)
    replaced by a dummy constant, ``values`` the infinite sums of the
    dummies (their closed forms when there are), ``undecided`` whether a
    sum is left whose convergence is not known."""

    def __init__(self, expr: Expr, values: dict[Dummy, Expr], undecided: bool) -> None:
        self.expr: Final[Expr] = expr
        self.values: Final[dict[Dummy, Expr]] = values
        self.undecided: Final[bool] = undecided


def _split_sums(expr: Expr, n: Symbol) -> _Sums:
    from sympy_extras.concrete.convergence import is_convergent
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.concrete.fouriersums import fourier_series_sum
    rules: dict[Basic, Basic] = {}
    values: dict[Dummy, Expr] = {}
    undecided = False
    for node in sorted(expr.atoms(Sum), key=str):
        if not isinstance(node, Sum):
            continue
        if not node.has(n):
            continue
        if len(node.limits) != 1:
            undecided = True
            continue
        k, lower, upper = node.limits[0]
        f = node.function
        if (lower.has(n) or f.has(n)) and not _has_sum(f):
            # not SymPy's: a sum over a range which moves with n
            moving = _moving_sum(f, k, lower, upper, n)
            if moving is None:
                undecided = True
                continue
            pieces: list[Expr] = []
            for piece in moving:
                if piece.exact:
                    # (the logarithm of a sum with a pole: it cancels a log(n) outside)
                    pieces.append(piece.factor*piece.value)
                    continue
                limit_value = Dummy('s')
                pieces.append(piece.factor*limit_value)
                values[limit_value] = piece.value
            rules[node] = add(*pieces)
            continue
        if lower.has(n) or f.has(n) or _has_sum(f) or not upper.has(n) or lower.is_integer is not True:
            undecided = True
            continue
        if not isinstance(_limit_inf(upper, n), Infinity):
            undecided = True
            continue
        # a trigonometric series with a closed form (a Fourier series of a Bernoulli polynomial): its
        # convergence is not decided below with a symbol in the frequency, and it has no other closed form
        series = fourier_series_sum(f, k, lower)
        if series is not None and not series.has(Infinity, NegativeInfinity, ComplexInfinity, NaN):
            constant = Dummy('s')
            rules[node] = constant
            values[constant] = series
            continue
        verdict = attempt(lambda: is_convergent(f, k, None, lower), settings.timeout, native=True)
        if verdict is None:
            undecided = True
            continue
        if verdict is False:
            # a divergent sum of a rational function with a closed form in the polygamma functions:
            # Sum(1/(k + 1/3), (k, 1, n)) - log(n) (the summation has none)
            closed_form = _polygamma_sum(f, k, lower, upper, n)
            if closed_form is not None:
                rules[node] = closed_form
            continue
        # the terms from the lower limit on: a sum of positive terms is positive
        j = Dummy('j', integer=True, nonnegative=True)
        shifted = as_expr(f.subs(k, lower + j))
        if shifted.is_positive is True:
            constant = Dummy('s', positive=True)
        elif shifted.is_negative is True:
            constant = Dummy('s', negative=True)
        else:
            constant = Dummy('s')
        whole = Sum(f, (k, lower, Infinity()))
        closed = attempt(lambda: whole.doit(), settings.timeout, native=True)
        value: Expr = whole
        if closed is not None and not _has_sum(closed) and not closed.has(Limit) and closed.is_finite is True:
            value = closed
        rules[node] = constant
        values[constant] = value
    if not rules:
        return _Sums(expr, values, undecided)
    replaced = as_expr(expr._xreplace_evaluated(rules))
    return _Sums(replaced, values, undecided or _has_unreplaced(replaced, n))


class _MovingSum:
    """A sum over a range which moves with ``n`` as ``factor`` (a function
    of ``n``) times a sequence with the finite limit ``value``."""

    def __init__(self, factor: Expr, value: Expr, exact: bool = False) -> None:
        self.factor: Final[Expr] = factor
        self.value: Final[Expr] = value
        #: the sequence is ``value`` itself, not only its limit
        self.exact: Final[bool] = exact


def _moving_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """``Sum(f, (k, lower, upper))`` whose summand or lower limit has
    ``n``, as a sum of factors times convergent sequences; ``None`` when
    it is not found.

    The terms of a convergent series between two limits which tend to
    infinity tend to 0 (Cauchy's criterion): ``Sum(1/k**2, (k, n, 2*n))``.

    A Riemann sum: when ``n*f(n*x, n)`` is ``c(n)*g(x)``, the sum is
    ``c(n)`` times ``sum(g(k/n)/n)``; with ``lower/n`` and ``upper/n``
    tending to the numbers ``a <= b`` and ``g`` continuous on a
    neighbourhood of ``[a, b]`` (on ``[a, b]`` when every ``k/n`` lies in
    it), this tends to the integral of ``g`` over ``[a, b]``:
    ``Sum(1/k, (k, n, 2*n))`` and ``Sum(1/(n + k), (k, 1, n))`` tend to
    ``log(2)``. ``g`` may have real parameters when it is continuous at
    every value of them: ``Sum(sin(k*x/n)/n, (k, 1, n))`` tends to the
    integral of ``sin(x*t)`` over ``[0, 1]``, with its cases in ``x``.

    A Riemann sum with waves of a frequency which does not depend on
    ``n`` (:func:`_oscillating_sum`).
    """
    from sympy_extras.concrete.convergence import is_convergent
    if k == n or k in lower.free_symbols or k in upper.free_symbols:
        return None
    if not f.has(n) and isinstance(_limit_inf(lower, n), Infinity) and isinstance(_limit_inf(upper, n), Infinity):
        if attempt(lambda: is_convergent(f, k, None, 1), settings.timeout, native=True) is True:
            return [_MovingSum(Integer(1), Integer(0))]
    found_pieces = _riemann_sum(f, k, lower, upper, n)
    if found_pieces is not None:
        return found_pieces
    waves = _oscillating_sum(f, k, lower, upper, n)
    if waves is not None:
        return waves
    found = _squeezed_sum(f, k, lower, upper, n)
    if found is not None:
        return [found]
    closed = _polygamma_sum(f, k, lower, upper, n)
    if closed is not None:
        return [_MovingSum(Integer(1), closed, True)]
    poles = _interior_pole_sum(f, k, lower, upper, n)
    return poles if poles is not None else _split_poles_sum(f, k, lower, upper, n)


def _split_poles_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """The sum of ``N(k, n)/D(k, n)`` whose numerator is no rational
    function of ``k`` and whose denominator is a polynomial in ``k`` with
    several factors: by the partial fractions of ``1/D``, each with the
    numerator ``N``, so that every sum has the poles of one factor. ``Sum(
    n*cos(k/n)/((k + n)*(k - n/2 + 1/3)), (k, 1, n))`` is ``n/(3*n/2 -
    1/3)`` times the difference of the sums with ``1/(k - n/2 + 1/3)`` (a
    pole inside the range) and with ``1/(k + n)`` (a Riemann sum)."""
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import BasePolynomialError
    if not f.has(k) or f.is_rational_function(k):
        return None
    numerator, denominator = _exponentials_above(*f.as_numer_denom())
    free, dependent = denominator.as_independent(k, as_Add=False)
    if not dependent.has(k) or dependent.is_polynomial(k) is not True:
        return None
    try:
        parts = attempt(lambda: apart(1/dependent, k), settings.timeout, native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if not isinstance(parts, Add) or not all(term.has(k) for term in parts.args):
        return None
    found: list[_MovingSum] = []
    for term in parts.args:
        outside, inside = as_expr(term).as_independent(k, as_Add=False)
        pieces = _moving_sum(numerator*inside, k, lower, upper, n)
        if pieces is None:
            return None
        found.extend(_MovingSum(piece.factor*outside/free, piece.value, piece.exact) for piece in pieces)
    return found


class _LinearRoot:
    """A term ``coefficient/(k - root)**order`` of the partial fractions
    in ``k`` of a summand, ``root = slope*n + shift`` with real numbers
    ``slope`` and ``shift``."""

    def __init__(self, coefficient: Expr, slope: Expr, shift: Expr, order: int) -> None:
        self.coefficient: Final[Expr] = coefficient
        self.slope: Final[Expr] = slope
        self.shift: Final[Expr] = shift
        self.order: Final[int] = order


def _real_linear(e: Expr, n: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(slope, shift)`` when ``e = slope*n + shift`` with real numbers."""
    slope = e.diff(n)
    shift = as_expr(e.subs(n, Integer(0)))
    if not _is_real_number(slope) or not _is_real_number(shift) or (e - slope*n - shift).expand() != 0:
        return None
    return slope, shift


def _linear_root(term: Expr, k: Symbol, n: Symbol) -> Optional[_LinearRoot]:
    """One term ``coefficient/(alpha*k + beta)**order`` with ``-beta/alpha
    = slope*n + shift``, else ``None``."""
    numerator, denominator = term.as_numer_denom()
    if numerator.has(k):
        return None
    free, dependent = denominator.as_independent(k, as_Add=False)
    base, exponent = dependent.as_base_exp()
    if not isinstance(exponent, Integer) or exponent.p < 1:
        return None
    alpha = base.diff(k)
    if alpha.has(k) or alpha.has(n) or not _is_real_number(alpha) or alpha.is_zero is not False:
        return None
    root = _real_linear(-as_expr(base.subs(k, Integer(0)))/alpha, n)
    if root is None:
        return None
    return _LinearRoot(numerator/(free*alpha**exponent.p), root[0], root[1], exponent.p)


class _PartialFractions:
    """A rational summand as ``polynomial`` (in ``k``) plus the terms
    ``roots``."""

    def __init__(self, roots: list[_LinearRoot], polynomial: Expr) -> None:
        self.roots: Final[list[_LinearRoot]] = roots
        self.polynomial: Final[Expr] = polynomial


def _partial_fractions(f: Expr, k: Symbol, n: Symbol) -> Optional[_PartialFractions]:
    """The summand as a polynomial in ``k`` plus terms
    ``coefficient/(k - root)**order`` whose roots are ``slope*n + shift``
    with real numbers; ``None`` when it is not one (no rational function
    of ``k``, a factor of the denominator of a higher degree)."""
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import BasePolynomialError
    if not f.has(k) or not f.is_rational_function(k):
        return None
    single = _linear_root(f, k, n)
    if single is not None:
        return _PartialFractions([single], Integer(0))
    try:
        parts = attempt(lambda: apart(f, k), settings.timeout, native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if parts is None:
        return None
    found: list[_LinearRoot] = []
    polynomial: list[Expr] = []
    for term in Add.make_args(parts):
        if term.is_polynomial(k):
            # (k/(n*(k - n + 1/3)) is 1/n + (n - 1/3)/(n*(k - n + 1/3)): the sum was not found)
            polynomial.append(term)
            continue
        root = _linear_root(term, k, n)
        if root is None:
            return None
        found.append(root)
    return _PartialFractions(found, add(*polynomial))


def _linear_roots(f: Expr, k: Symbol, n: Symbol) -> Optional[list[_LinearRoot]]:
    """The roots of :func:`_partial_fractions`, at least one."""
    parts = _partial_fractions(f, k, n)
    return None if parts is None or not parts.roots else parts.roots


def _polygamma_at(order: int, argument: Expr, n: Symbol) -> Optional[Expr]:
    """``polygamma(order, argument)`` for ``argument = slope*n + shift``
    in a form whose arguments do not tend to ``-oo``: with a negative
    integer ``slope`` and a ``shift`` which is no integer, by the
    reflection formula ([DLMF]_ 5.15.6 for the derivatives)

    ``psi^(j)(z) = (-1)**j*psi^(j)(1 - z) - d^j/dz^j (pi*cot(pi*z))``,

    whose last term has the period 1 and is the number at ``z = shift``.
    ``None`` when a pole of the function is met (an integer ``shift``
    which is reached) or the slope is negative and no integer (the last
    term then depends on the class of ``n``:
    :func:`_classes_of_the_roots`)."""
    from sympy_extras.core.numbers import pi
    from sympy_extras.functions.elementary.trigonometric import cot
    from sympy_extras.functions.special.gamma_functions import polygamma
    form = _real_linear(argument, n)
    if form is None:
        return None
    slope, shift = form
    if slope.is_positive is True:
        return polygamma(Integer(order), argument)
    if slope.is_zero is True:
        if shift.is_positive is True or shift.is_integer is False:
            return _polygamma_number(order, shift)
        return None
    if slope.is_negative is not True or not isinstance(slope, Integer) or shift.is_integer is not False:
        return None
    y = Dummy('y', real=True)
    periodic = pi*cot(pi*y)
    for _ in range(order):
        periodic = periodic.diff(y)
    return (-1)**order*polygamma(Integer(order), 1 - argument) - as_expr(periodic.subs(y, shift))


def _polygamma_number(order: int, z: Expr) -> Expr:
    """``polygamma(order, z)`` at a number which is no integer below 1,
    for a rational one with the argument brought into ``(0, 1]`` by
    ``psi^(m)(z + 1) = psi^(m)(z) + (-1)**m*m!/z**(m + 1)`` ([DLMF]_
    5.15.5): one constant for every argument of a class modulo 1, so
    that ``polygamma(1, 3/2)`` is ``pi**2/2 - 4`` and cancels (the node
    does not evaluate there, and the limit of ``n`` times a hidden zero
    was ``nan``)."""
    from math import factorial
    from sympy_extras.functions.special.gamma_functions import polygamma
    if order == 0 or not isinstance(z, Rational) or isinstance(z, Integer):
        return polygamma(Integer(order), z)
    steps = z.p//z.q
    base = z - steps
    if abs(steps) > 64:
        return polygamma(Integer(order), z)
    factor = Integer((-1)**order*factorial(order))
    terms: list[Expr] = [polygamma(Integer(order), base)]
    for i in range(steps):
        terms.append(factor/(base + i)**(order + 1))
    for i in range(1, -steps + 1):
        terms.append(-factor/(base - i)**(order + 1))
    return add(*terms)


def _polygamma_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[Expr]:
    """The sum of a rational function of ``k`` whose partial fractions
    are terms ``c/(k - root)**m`` with roots ``slope*n + shift``, between
    limits which are linear in ``n``, in closed form:

    ``sum(1/(k - r)**m, k = L ... U) = (-1)**(m + 1)*(psi^(m - 1)(U + 1 - r) - psi^(m - 1)(L - r))/(m - 1)!``

    with the polygamma functions written by :func:`_polygamma_at`, so
    that the limit is found from their expansions at ``+oo``. A root
    between the limits which is no integer is a pole inside the range
    of the points ``k/n``: ``Sum(1/(k - n + 1/3), (k, 1, 2*n))`` is
    ``psi(n + 4/3) - psi(n - 1/3) + pi*cot(pi/3)``, which tends to
    ``pi/sqrt(3)`` (the principal value ``log(1)`` of the integral of
    ``1/(x - 1)`` over ``(0, 2)`` and the term of the position of the
    points with respect to the pole). ``None`` when a term of the sum
    is not defined (an integer root in the range), or the form is not
    this one."""
    from math import factorial
    from sympy_extras.concrete.expr_with_limits import sum_
    parts = _partial_fractions(f, k, n)
    width = _real_linear(upper - lower, n)
    if parts is None or not parts.roots or width is None or width[0].is_positive is not True:
        return None
    if _real_linear(lower, n) is None:
        return None
    terms: list[Expr] = []
    if parts.polynomial != 0:
        # the polynomial part by the sums of the powers
        powers = _summed(sum_(parts.polynomial, (k, lower, upper)))
        if _has_sum(powers):
            return None
        terms.append(powers)
    for root in parts.roots:
        position = root.slope*n + root.shift
        above = _polygamma_at(root.order - 1, upper + 1 - position, n)
        below = _polygamma_at(root.order - 1, lower - position, n)
        if above is None or below is None:
            return None
        terms.append(root.coefficient*Integer((-1)**(root.order + 1))*(above - below)/Integer(factorial(root.order - 1)))
    return add(*terms)


class _SimplePole:
    """A summand ``numerator/(k - root)**order`` whose numerator is no
    rational function of ``k``: ``root = slope*n + shift``."""

    def __init__(self, numerator: Expr, slope: Expr, shift: Expr, order: int) -> None:
        self.order: Final[int] = order
        self.numerator: Final[Expr] = numerator
        self.slope: Final[Expr] = slope
        self.shift: Final[Expr] = shift


def _simple_pole(f: Expr, k: Symbol, n: Symbol) -> Optional[_SimplePole]:
    """The summand as ``N(k, n)/(k - root)**m`` when its denominator has
    one factor with ``k``, linear, with a root ``slope*n + shift``, and
    it is no rational function of ``k`` (those have their partial
    fractions)."""
    if not f.has(k) or f.is_rational_function(k):
        return None
    numerator, denominator = _exponentials_above(*f.as_numer_denom())
    free, dependent = denominator.as_independent(k, as_Add=False)
    if not dependent.has(k):
        return None
    root = _linear_root(1/dependent, k, n)
    if root is None:
        return None
    return _SimplePole(numerator*root.coefficient/free, root.slope, root.shift, root.order)


def _interior_pole_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """``Sum(N(k, n)/(k - r), (k, lower, upper))`` with ``r = slope*n +
    shift`` strictly inside the range and ``N(n*x, n) = c(n)*g(x)`` with
    ``g`` continuously differentiable on the interval ``[a, b]`` of the
    points ``k/n``: the summand is

    ``(N(k) - N(r))/(k - r) + N(r)/(k - r)``.

    The first part is ``c(n)/n`` times the divided difference ``(g(x) -
    g(y))/(x - y)`` at ``x = k/n``, ``y = r/n``, a continuous function of
    both, so that its sums tend to the integral of ``(g(x) - g(slope))/(x
    - slope)`` over ``[a, b]`` (taken on each side of ``slope``, where
    the integrand has its removable singularity); the second is
    ``N(r)`` times the sum of :func:`_polygamma_sum`, the principal
    value and the term of the position of the points with respect to
    the pole. ``Sum(cos(k/n)/(k - n + 1/3), (k, 1, 2*n))`` tends to
    ``cos(1)*pi/sqrt(3) - 2*sin(1)*Si(1)``.

    With a root outside ``[a, b]`` the sum tends to the integral of
    ``g(x)/(x - slope)``, ``r/n`` tending to ``slope``. With ``(k -
    r)**m``, ``m >= 2``, and ``r`` inside, the first part is ``O(log(n)/
    n)`` and the sum tends to ``g(slope)`` times the one of ``1/(k -
    r)**m``."""
    from sympy_extras.assumptions.analysis import _continuous_on
    from sympy_extras.sets.sets import interval
    pole = _simple_pole(f, k, n)
    if pole is None:
        return None
    shape = _riemann_shape(pole.numerator/n, k, lower, upper, n)
    if shape is None or shape.g.free_symbols != {shape.x}:
        return None
    factor, g, x, a, b = shape.factor, shape.g, shape.x, shape.a, shape.b
    slope = pole.slope
    outside = (a - slope).is_positive is True or (slope - b).is_positive is True
    if outside and pole.order != 1:
        return None
    if not outside and ((slope - a).is_positive is not True or (b - slope).is_positive is not True):
        return None
    # the points k/n lie in [a, b], or in a neighbourhood of it
    inside = all(not margin.has(n) and margin.is_nonnegative is True
                 for margin in ((lower - a*n).expand(), (b*n - upper).expand()))
    margin_ = Integer(0) if inside else Rational(1, 1000)
    domain = interval(a - margin_, b + margin_)
    for function in (g, g.diff(x)):
        if attempt(lambda: _continuous_on(function, x, domain), settings.timeout, native=True) is not True:
            return None
    if outside:
        whole = _riemann_value(_RiemannData(Integer(1), g/(x - slope), x, a, b, True))
        return None if whole is None else [_MovingSum(factor, whole)]
    root = slope*n + pole.shift
    low, high = _real_linear(lower, n), _real_linear(upper, n)
    if not isinstance(slope, Rational) or slope.q > _MAX_CLASSES or low is None or high is None \
            or not isinstance(low[0], Integer) or not isinstance(high[0], Integer):
        return None
    at_the_pole = as_expr(pole.numerator.subs(k, root))
    of_the_pole: _MovingSum
    if slope.q == 1:
        principal = _polygamma_sum(1/(k - root)**pole.order, k, lower, upper, n)
        if principal is None:
            return None
        if pole.order > 1:
            settled = _limit_inf(principal, n)
            if settled is None or not _is_real_number(settled) or settled.is_finite is not True:
                return None
            principal = settled
        of_the_pole = _MovingSum(at_the_pole, principal, True)
    else:
        # a fractional slope: the position of the points with respect to the pole, and the limit of the
        # sum of 1/(k - root), depend on the class of n modulo its denominator
        index = Dummy('n', integer=True, positive=True)
        limits: list[Expr] = []
        for j in range(slope.q):
            rule: dict[Basic, Basic] = {n: slope.q*index + j}
            principal = _polygamma_sum(as_expr((1/(k - root)**pole.order)._xreplace_evaluated(rule)), k,
                                       as_expr(lower._xreplace_evaluated(rule)), as_expr(upper._xreplace_evaluated(rule)),
                                       index)
            of_class = None if principal is None else _limit_inf(principal, index)
            if of_class is None or not _is_real_number(of_class) or of_class.is_finite is not True:
                return None
            limits.append(of_class)
        bounds = _bounds_of_the_classes(limits)
        if bounds is None:
            return None
        of_the_pole = _MovingSum(at_the_pole, bounds)
    if pole.order > 1:
        # (the rest is o(factor): the numerator at the slope, not at the root, which may be smaller)
        return [_MovingSum(factor, as_expr(g.subs(x, slope))*of_the_pole.value)]
    difference = (as_expr(g.subs(x, x + slope)) - as_expr(g.subs(x, slope)))/x
    difference = _collected_by_constants(_angle_sums_expanded(difference, x), x)
    below = _riemann_value(_RiemannData(Integer(1), difference, x, a - slope, Integer(0), True))
    above = _riemann_value(_RiemannData(Integer(1), difference, x, Integer(0), b - slope, True))
    if below is None or above is None:
        return None
    return [_MovingSum(factor, (below + above).expand()), of_the_pole]


def _classes_of_the_roots(e: Expr, n: Symbol) -> int:
    """The least ``q`` such that the roots in ``k`` of the summands of
    the sums of ``e`` (:func:`_linear_roots`) and the limits of these
    sums have integer slopes in ``N`` once ``n = q*N + j``; 1 when there
    is no such sum or a slope is irrational or ``q`` is above 12."""
    from math import lcm
    from sympy_extras.concrete.expr_with_limits import Sum
    q = 1
    for node in e.atoms(Sum):
        if not isinstance(node, Sum) or len(node.limits) != 1 or not node.function.has(n):
            continue
        k, lower, upper = node.limits[0]
        if _has_sum(node.function):
            continue
        roots = _linear_roots(node.function, k, n)
        low, high = _real_linear(lower, n), _real_linear(upper, n)
        if roots is None or low is None or high is None:
            continue
        for slope in [root.slope for root in roots] + [low[0], high[0]]:
            if not isinstance(slope, Rational):
                return 1
            q = lcm(q, slope.q)
    return q if q <= 12 else 1


class _PeriodicWave:
    """A node ``f(slope*n + shift)`` of a trigonometric function with
    ``slope`` a rational multiple of ``pi`` and ``shift`` free of ``n``:
    over the integers it has the period ``period`` in ``n``."""

    def __init__(self, node: Expr, slope: Expr, shift: Expr, period: int) -> None:
        self.node: Final[Expr] = node
        self.slope: Final[Expr] = slope
        self.shift: Final[Expr] = shift
        self.period: Final[int] = period

    def at(self, residue: int) -> Expr:
        """The value of the node at every ``n`` of the class ``residue``
        modulo a multiple of the period."""
        argument = self.slope*Integer(residue % self.period) + self.shift
        node = self.node
        if isinstance(node, Sin):
            return sin(argument)
        if isinstance(node, Cos):
            return cos(argument)
        if isinstance(node, Tan):
            return tan(argument)
        if isinstance(node, Cot):
            return cot(argument)
        if isinstance(node, Sec):
            return sec(argument)
        return csc(argument)


def _periodic_waves(e: Expr, n: Symbol) -> list[_PeriodicWave]:
    """The trigonometric nodes of ``e`` which are periodic sequences of
    the integer ``n`` (outside the sums over an index: their summands are
    not sequences of ``n`` alone)."""
    from math import gcd
    from sympy_extras.concrete.expr_with_limits import Sum
    inside: set[Basic] = set()
    for node in e.atoms(Sum):
        inside |= node.atoms(Sin, Cos, Tan, Cot, Sec, Csc)
    found: list[_PeriodicWave] = []
    for node in sorted(e.atoms(Sin, Cos, Tan, Cot, Sec, Csc) - inside, key=str):
        if not isinstance(node, (Sin, Cos, Tan, Cot, Sec, Csc)) or len(node.args) != 1 or not node.has(n):
            continue
        argument = node.args[0]
        slope = argument.diff(n)
        ratio = slope/pi
        if not isinstance(ratio, Rational) or ratio == 0:
            continue
        shift = (argument - slope*n).expand()
        if shift.has(n):
            continue
        # the least N with slope*N a multiple of the period of the function (pi or 2*pi)
        half = isinstance(node, (Tan, Cot))
        whole = ratio.q if half else 2*ratio.q
        found.append(_PeriodicWave(node, slope, shift, whole//gcd(whole, abs(ratio.p))))
    return found


def _is_fast_wave(node: Basic, k: Symbol, n: Symbol) -> bool:
    """Whether ``node`` is a sine or cosine of ``alpha*k + beta`` with a
    real ``alpha`` which has neither ``k`` nor ``n`` and is not the
    number zero, and a real ``beta`` without ``k`` and ``n``."""
    if not isinstance(node, (Sin, Cos)):
        return False
    argument = as_expr(node.args[0])
    if k not in argument.free_symbols:
        return False
    alpha = argument.diff(k)
    beta = as_expr(argument.subs(k, 0))
    if alpha.has(k) or alpha.has(n) or alpha.is_real is not True or beta.has(n) or beta.is_real is not True:
        return False
    if alpha.is_zero is True or (alpha.is_zero is None and not alpha.free_symbols):
        return False
    return (argument - alpha*k - beta).expand() == 0


def _mean_of_wave(wave: Wave) -> Optional[Expr]:
    """The mean of ``sin(alpha*k + beta)`` or ``cos(alpha*k + beta)`` over
    the integers ``k``: 0 when ``alpha`` is no multiple of ``2*pi`` (the
    partial sums are bounded, Lagrange's identities), the constant value
    of the wave at a multiple; with a symbol in ``alpha`` the two cases.
    ``None`` when it is not decided which holds for a number."""
    constant = sin(wave.beta) if wave.sine else cos(wave.beta)
    half = sin(wave.alpha/2)
    if half.is_zero is True:
        return constant
    if half.is_zero is False:
        return Integer(0)
    if not wave.alpha.free_symbols:
        return None
    if constant == 0:
        return Integer(0)
    return piecewise((constant, eq(half, 0)), (Integer(0), True))


def _oscillating_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """A Riemann sum with waves: ``f`` a polynomial in sines and cosines
    of ``alpha*k + beta`` (``alpha`` real, without ``n``) and in
    ``(-1)**k`` whose coefficients ``h(k, n)`` are summands of Riemann
    sums, ``n*h(n*x, n) = c(n)*g(x)`` (:func:`_riemann_data`). The
    products of waves are written as sums of waves ``w``
    (:func:`~sympy_extras.concrete.fouriersums.waves_of_product`), and

    ``sum(w(k)*g(k/n))/n -> mean(w)*integral(g)``

    with the mean of :func:`_mean_of_wave`: the wave less its mean has
    bounded partial sums ``W``, and by Abel's summation the sum of
    ``w(k)*p(k/n)`` is at most ``W`` times the variation of ``p`` plus
    its last value, for a polynomial ``p`` which approximates the
    continuous ``g`` uniformly; next to a singular end of an improper
    integral ``g`` is monotone and the bound is ``2*W*max(abs(g(k/n)))/n``,
    which tends to 0 (:func:`_improper_riemann_sum`).
    ``Sum((-1)**k*exp(k/n)/n, (k, 1, n))`` and ``Sum(cos(k)*k/n**2, (k, 1,
    n))`` tend to 0, ``Sum(cos(k*x)/n, (k, 1, n))`` to 1 where ``x`` is a
    multiple of ``2*pi`` and to 0 elsewhere. ``None`` when ``f`` is not
    of this kind."""
    waves: list[Expr] = [node for node in sorted(f.atoms(Sin, Cos), key=str)
                         if isinstance(node, Expr) and _is_fast_wave(node, k, n)]
    waves += [node for node in sorted(f.atoms(Pow), key=str)
              if isinstance(node, Expr) and alternating_sign(node, k) is not None and not node.has(n)]
    if not waves:
        return None
    names = [Dummy('w') for _ in waves]
    hidden: dict[Basic, Basic] = {wave: name for wave, name in zip(waves, names)}
    shown: dict[Basic, Basic] = {name: wave for wave, name in zip(waves, names)}
    by_monomial: dict[Expr, Expr] = {}
    for term in Add.make_args(as_expr(f.xreplace(hidden)).expand()):
        coefficient, monomial = term.as_independent(*names, as_Add=False)
        if monomial.is_polynomial(*names) is not True:
            return None
        by_monomial[monomial] = by_monomial.get(monomial, Integer(0)) + coefficient
    found: list[_MovingSum] = []
    for monomial, h in by_monomial.items():
        if h == 0:
            continue
        factors = [as_expr(factor.xreplace(shown)) for factor in Mul.make_args(monomial)]
        product = waves_of_product([factor for factor in factors if factor != 1], k)
        if product is None:
            return None
        means: list[Expr] = []
        for weight, wave in product:
            mean = weight if wave is None else _mean_of_wave(wave)
            if mean is None:
                return None
            means.append(mean if wave is None else weight*mean)
        mean_value = add(*means)
        data = _riemann_data(h, k, lower, upper, n)
        if data is None:
            return None
        if mean_value == 0 and data.proper:
            found.append(_MovingSum(data.factor, Integer(0)))
            continue
        value = _riemann_value(data)
        if value is None:
            return None
        found.append(_MovingSum(data.factor, mean_value*value))
    return found if found else [_MovingSum(Integer(1), Integer(0))]


def _squeezed_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[_MovingSum]:
    """A sum of terms which are equal up to a relative error which
    vanishes uniformly: when the summand is real and monotone in ``k``
    (the derivative in a real variable is of one sign, by the assumptions)
    the sum of the ``N = upper - lower + 1`` terms lies between ``N*f(lower)``
    and ``N*f(upper)``; when ``f(upper)/f(lower)`` tends to 1 (the terms
    are then of one sign from some point on) it is ``N*f(lower)`` times a
    sequence which tends to 1: ``Sum(1/sqrt(n**2 + k), (k, 1, n))`` is
    ``n/sqrt(n**2 + 1)`` times such a sequence. ``None`` otherwise."""
    count = (upper - lower + 1).expand()
    many = _limit_inf(count, n)
    if many is None or not (isinstance(many, Infinity) or (many.is_number and many.is_positive is True)):
        return None
    if lower.is_real is not True or upper.is_real is not True:
        return None
    x = Dummy('x', positive=True) if lower.is_positive is True else Dummy('x', real=True)
    fx = as_expr(f.subs(k, x))
    if fx.is_real is not True:
        return None
    derivative = fx.diff(x)
    candidates: list[Expr] = [derivative, derivative.together(), derivative.factor()]
    if not any(d.is_nonnegative is True or d.is_nonpositive is True for d in candidates):
        return None
    first = as_expr(f.subs(k, lower))
    last = as_expr(f.subs(k, upper))
    ratio = _limit_inf(last/first, n)
    if ratio is None or ratio != 1:
        return None
    return _MovingSum(count*first, Integer(1))


class _RiemannData:
    """A summand ``f(k, n) = factor(n)*g(k/n)/n`` whose sums over the
    points ``k/n`` tend to ``factor`` times the integral of ``g`` over
    ``(a, b)``; ``proper`` when ``g`` is continuous on the closed interval
    (on a neighbourhood of it when points lie outside)."""

    def __init__(self, factor: Expr, g: Expr, x: Dummy, a: Expr, b: Expr, proper: bool) -> None:
        self.factor: Final[Expr] = factor
        self.g: Final[Expr] = g
        self.x: Final[Dummy] = x
        self.a: Final[Expr] = a
        self.b: Final[Expr] = b
        self.proper: Final[bool] = proper


def _riemann_shape(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[_RiemannData]:
    """The summand as ``factor(n)*g(k/n)/n`` and the limits ``a <= b`` of
    the ends of the points ``k/n``, ``g`` with real parameters only;
    nothing is said of the convergence of the sums (``proper`` is not
    meant)."""
    a = _limit_inf(lower/n, n)
    b = _limit_inf(upper/n, n)
    if a is None or b is None or not _is_real_number(a) or not _is_real_number(b) or (b - a).is_nonnegative is not True:
        return None
    x = Dummy('x', real=True)
    scaled = n*as_expr(f.subs(k, n*x))
    candidates: list[Expr] = [scaled, scaled.factor(), scaled.simplify()]
    for candidate in candidates:
        factor, g = candidate.as_independent(x, as_Add=False)
        if not g.has(n):
            break
    else:
        return None
    # real parameters: the sums converge at every value of them when g is continuous in x at every one
    parameters = g.free_symbols - {x}
    if any(not isinstance(s, Symbol) or s.is_real is not True for s in parameters):
        return None
    return _RiemannData(factor, g, x, a, b, False)


def _riemann_data(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[_RiemannData]:
    """The Riemann sum of :func:`_moving_sum`, before its integral."""
    from sympy_extras.assumptions.analysis import _continuous_on
    from sympy_extras.sets.sets import interval
    shape = _riemann_shape(f, k, lower, upper, n)
    if shape is None:
        return None
    factor, g, x, a, b = shape.factor, shape.g, shape.x, shape.a, shape.b
    parameters = g.free_symbols - {x}
    # the points k/n of the sum lie in [a, b], or in a neighbourhood of it from some n on
    inside = True
    for margin in (lower - a*n, b*n - upper):
        distance = margin.expand()
        if distance.has(n) or distance.is_nonnegative is not True:
            inside = False
    margin_ = Integer(0) if inside else Rational(1, 1000)
    domain = interval(a - margin_, b + margin_)
    proper = True
    if attempt(lambda: _continuous_on(g, x, domain), settings.timeout, native=True) is not True:
        if inside and _removable_singularities(g, x, a, b, lower - a*n, b*n - upper):
            # g is continuous on [a, b] once it has its limits at these points, which no k/n is
            return _RiemannData(factor, g, x, a, b, True)
        if parameters or not _improper_riemann_sum(g, x, a, b, lower - a*n, b*n - upper):
            return None
        proper = False
    return _RiemannData(factor, g, x, a, b, proper)


def _removable_singularities(g: Expr, x: Dummy, a: Expr, b: Expr, below: Expr, above: Expr) -> bool:
    """Whether ``g`` is continuous on ``[a, b]`` but for removable
    singularities at points which no ``k/n`` of the sum is, at every
    value of its real parameters: ``sin(t*x)/x`` at ``x = 0`` for the sums
    over ``k`` from 1 on (``Sum(sin(k*t/n)/k, (k, 1, n))`` tends to
    ``Si(t)``).

    ``g = N/D`` with ``N`` and its first derivatives continuous on ``[a,
    b]``; the factors of ``D`` do not vanish there, or are powers of
    polynomials in ``x`` with numerical coefficients, whose real zeros
    ``c`` in ``[a, b]``, of the multiplicity ``m`` in ``D``, are found;
    ``N`` and its derivatives of the orders below ``m`` vanish at ``c``
    identically in the parameters, so that ``N/(x - c)**m`` is continuous
    there by Taylor's formula with the integral remainder (``N`` has
    ``m`` continuous derivatives). A point ``c`` is an end which the
    points of the sum keep off (a positive distance over ``n``) or an
    irrational number inside (the ``k/n`` are rational; at a rational
    point the summand is undefined for some ``n``). The Riemann sums of
    the continuous extension of ``g`` tend to its integral."""
    from sympy_extras.assumptions.analysis import _continuous_on, _is_rational_in, _real_zeros_in
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.sets.sets import interval
    from sympy_extras.simplify.radsimp import fraction
    if (b - a).is_positive is not True:
        return False
    margins: list[Expr] = [below.expand(), above.expand()]
    if any(not _is_real_number(m) or m.is_nonnegative is not True for m in margins):
        return False
    numerator, denominator = fraction(together(g))
    closed = interval(a, b)
    orders: dict[Expr, int] = {}
    for factor in Mul.make_args(denominator):
        if attempt(lambda: _continuous_on(1/factor, x, closed), settings.timeout, native=True) is True:
            continue
        base, exponent = factor.as_base_exp()
        if not isinstance(exponent, Integer) or exponent.p <= 0 or base.free_symbols != {x} \
                or not _is_rational_in(base, x):
            return False
        known, zeros = _real_zeros_in(base, x, closed)
        if not known or not zeros:
            return False
        for c in zeros:
            multiplicity = 0
            derivative = base
            while True:
                at = as_expr(derivative.subs(x, c)).expand()
                if at.is_zero is not True:
                    if at.is_zero is not False:
                        number = reliable_value(at, 20)
                        if number is None or number.is_zero is not False:
                            return False
                    break
                multiplicity += 1
                derivative = derivative.diff(x)
            if multiplicity == 0:
                return False
            orders[c] = orders.get(c, 0) + multiplicity*exponent.p
    if not orders:
        return False
    for c in orders:
        if c == a:
            if margins[0].is_positive is not True:
                return False
        elif c == b:
            if margins[1].is_positive is not True:
                return False
        elif c.is_rational is not False:
            return False
    derivative = numerator
    for j in range(max(orders.values()) + 1):
        if attempt(lambda: _continuous_on(derivative, x, closed), settings.timeout, native=True) is not True:
            return False
        for c, m in orders.items():
            if j < m:
                at = as_expr(derivative.subs(x, c))
                if at.is_zero is not True and at.simplify().is_zero is not True:
                    return False
        derivative = derivative.diff(x)
    return True


def _riemann_value(data: _RiemannData) -> Optional[Expr]:
    """The integral of the Riemann sum, ``None`` when it is not found (or
    is not finite)."""
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import is_unevaluated
    g, x, a, b = data.g, data.x, data.a, data.b
    if a == b:
        return Integer(0)
    by_poles = _integral_by_poles(g, x, a, b)
    if by_poles is not None:
        return by_poles
    # from the other end too: the integral of sin(pi*x)/(1 - x) over (0, 1), whose removable singularity is
    # at the upper end, is not found (in 5 s), that of sin(pi*x)/x is; the end where g is defined first
    mirrored = as_expr(g.subs(x, a + b - x)).expand(trig=True)
    # (the mirrored one over its denominator first: the terms of (cos(pi*x)**2 - 1)/x**2 have no integral
    # one by one, and the expanded form was not integrated)
    # (and with the sines and cosines of sums only expanded: cos(2 - 2*x) as cos(2)*cos(2*x) + sin(2)*sin(2*x),
    # not in powers of cos(x), which were not integrated over x**2)
    # (and the products and powers of sines and cosines as sums first: sin(1 - x)**2 and its pole part with
    # sin(1)**2 and sin(2) have the constants cos(2) and sin(2) in common then)
    from sympy_extras.simplify.fu import TR8
    moved = as_expr(g.subs(x, a + b - x))
    collected = _collected_by_constants(_angle_sums_expanded(TR8(moved), x), x)
    integrands = [g, collected]
    if _undefined_at(g, x, b) and not _undefined_at(g, x, a):
        integrands.reverse()
    for other in (_collected_by_constants(_angle_sums_expanded(moved, x), x), _collected_by_constants(mirrored, x),
                  mirrored):
        if other not in integrands:
            integrands.append(other)
    value: Optional[Expr] = None
    for integrand in integrands:
        value = attempt(lambda: definite_integral(integrand, (x, a, b)), settings.timeout, native=True)
        if value is not None:
            value = _cases_of_a_real_parameter(value, integrand, x, a, b)
        if value is not None and not is_unevaluated(value) and not value.has(x):
            break
        value = None
    if value is None:
        return None
    if value.has(Infinity, NegativeInfinity, ComplexInfinity, NaN):
        return None
    if g.free_symbols - {x}:
        # the integral of a function which is continuous on [a, b] at every value of the parameters
        if not data.proper or not _agrees_on_every_side(value, g, x, a, b):
            return None
        return value
    if not value.is_number or value.is_finite is not True:
        return None
    return value


def _integral_by_poles(g: Expr, x: Dummy, a: Expr, b: Expr) -> Optional[Expr]:
    """The integral over ``[a, b]`` of ``N(x)/D(x)``, ``N`` no rational
    function and ``D`` a polynomial whose roots are real numbers outside
    ``[a, b]``: by the partial fractions of ``1/D``, each term ``N(x)/(x -
    p)**m`` in the distance from its pole, ``cos(x)/(x + 1)`` over ``[0,
    1]`` as ``(cos(1)*cos(u) + sin(1)*sin(u))/u`` over ``[1, 2]`` (the
    integrator found it in this form only, after 100 s in the other
    one). ``None`` when the form is not this one."""
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import is_unevaluated
    from sympy_extras.polys.partfrac import apart
    from sympy_extras.polys.polyerrors import BasePolynomialError
    if g.free_symbols != {x} or g.is_rational_function(x):
        return None
    numerator, denominator = _exponentials_above(*g.as_numer_denom())
    free, dependent = denominator.as_independent(x, as_Add=False)
    if not dependent.has(x) or dependent.is_polynomial(x) is not True:
        return None
    try:
        parts = attempt(lambda: apart(1/dependent, x), settings.timeout, native=True)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    if parts is None:
        return None
    index = Dummy('n')
    roots: list[_LinearRoot] = []
    for term in Add.make_args(parts):
        # (of the form slope*n + shift with the slope 0)
        root = _linear_root(term, x, index)
        if root is None or not ((a - root.shift).is_positive is True or (root.shift - b).is_positive is True):
            return None
        roots.append(root)
    if all(root.shift.is_zero is True for root in roots):
        return None
    total: list[Expr] = []
    for root in roots:
        side = 1 if (a - root.shift).is_positive is True else -1
        moved = as_expr(numerator.subs(x, root.shift + side*x))*root.coefficient*side**root.order/(free*x**root.order)
        low, high = (a - root.shift, b - root.shift) if side == 1 else (root.shift - b, root.shift - a)
        integrand = _collected_by_constants(_angle_sums_expanded(moved, x), x)
        value = attempt(lambda: definite_integral(integrand, (x, low, high)), settings.timeout, native=True)
        if value is None or is_unevaluated(value) or value.has(x) or value.is_finite is not True:
            return None
        total.append(value)
    return add(*total)


def _angle_sums_expanded(e: Expr, x: Dummy) -> Expr:
    """``e`` with ``sin(c + u)`` and ``cos(c + u)``, ``c`` free of ``x``
    and ``u`` not, written by the addition formulas."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Sin) | e.atoms(Cos):
        if not isinstance(node, (Sin, Cos)):
            continue
        argument = node.args[0]
        if not isinstance(argument, Expr):
            continue
        constant, moving = argument.expand().as_independent(x, as_Add=True)
        if constant == 0 or moving == 0:
            continue
        if isinstance(node, Sin):
            rules[node] = sin(constant)*cos(moving) + cos(constant)*sin(moving)
        else:
            rules[node] = cos(constant)*cos(moving) - sin(constant)*sin(moving)
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _exponentials_above(numerator: Expr, denominator: Expr) -> tuple[Expr, Expr]:
    """A quotient with the exponential factors of its denominator above:
    ``(exp(-x) - 1)/x`` has an integral which is found, ``(1 - exp(x))/(
    x*exp(x))`` was not integrated."""
    for factor in Mul.make_args(denominator):
        if isinstance(factor, Exp):
            numerator, denominator = numerator/factor, denominator/factor
    return numerator, denominator


def _collected_by_constants(e: Expr, x: Dummy) -> Expr:
    """``e`` as ``sum(c*N_c)/D`` with ``N/D`` its numerator and
    denominator and the terms of ``N`` collected by their constant
    factors ``c`` which are not rational numbers: ``(cos(1)*(cos(x) - 1) +
    sin(1)*(sin(x) - x))/x**2``, whose two parts have integrals over ``(0,
    1)`` (``cos(1)*cos(x)/x**2``, ``sin(1)*sin(x)/x**2``, ``-sin(1)/x``
    and ``-cos(1)/x**2`` have none)."""
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = _exponentials_above(*fraction(together(e)))
    denominator = denominator.expand()
    groups: dict[Expr, Expr] = {}
    for term in Add.make_args(numerator.expand()):
        constant, moving = term.as_independent(x, as_Add=False)
        number, rest = constant.as_coeff_Mul()
        groups[rest] = groups.get(rest, Integer(0)) + number*moving
    total: Expr = Integer(0)
    for rest, group in groups.items():
        total = total + rest*(group/denominator)
    return total


def _undefined_at(g: Expr, x: Dummy, point: Expr) -> bool:
    there = as_expr(g.subs(x, point))
    return there.has(NaN, ComplexInfinity, Infinity, NegativeInfinity)


def _nonzero_points(condition: Basic, t: Symbol) -> Optional[list[Expr]]:
    """The values of the real symbol ``t`` at which ``condition`` fails
    when it is a conjunction of ``Abs(arg(E**m)) <= 0`` with ``E`` real
    and linear in ``t`` and ``m`` an even integer which is not 0 (the
    power is positive unless ``E`` is 0, where it is 0 or infinite):
    the zeros of the ``E``; ``None`` for another condition."""
    from sympy_extras.core.logic import And
    from sympy_extras.core.relational import Le
    from sympy_extras.functions.elementary.complexes import Abs, Arg
    parts = list(condition.args) if isinstance(condition, And) else [condition]
    points: list[Expr] = []
    for part in parts:
        if not isinstance(part, Le) or part.args[1] != 0:
            return None
        modulus = part.args[0]
        if not isinstance(modulus, Abs) or not isinstance(modulus.args[0], Arg):
            return None
        power = modulus.args[0].args[0]
        if not isinstance(power, Pow) or not isinstance(power.exp, Integer) or power.exp.p == 0 or power.exp.p % 2:
            return None
        base = power.base
        slope = base.diff(t)
        if base.is_real is not True or base.free_symbols != {t} or slope.has(t) or slope.is_zero is not False:
            return None
        point = -as_expr(base.subs(t, Integer(0)))/slope
        if as_expr(base.subs(t, point)).expand() != 0:
            return None
        points.append(point)
    return points


def _cases_of_a_real_parameter(value: Expr, g: Expr, x: Dummy, a: Expr, b: Expr) -> Expr:
    """``value``, an integral of ``g`` over ``(a, b)``, without its
    unevaluated last case when the cases before it cover every value of
    the one real parameter ``t`` of ``g``: equations ``t = c`` and then a
    case which only asks that real linear expressions of ``t`` are not 0
    (:func:`_nonzero_points`). A zero which has no case of its own gets
    the integral at that value of the parameter, unless the general case
    has that value there.

    The integral of ``(cos(t*x) - 1)/x**2`` over ``(0, 1)`` comes as
    ``-t*Si(t) - cos(t) + 1`` under ``Abs(arg(t**(-2))) <= 0`` and
    unevaluated otherwise, that is at ``t = 0``, where it is 0."""
    from sympy_extras.core.logic import Boolean, BooleanTrue
    from sympy_extras.core.relational import Eq
    from sympy_extras.functions.elementary.piecewise import ExprCondPair, Piecewise
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import is_unevaluated
    parameters = [s for s in g.free_symbols - {x} if isinstance(s, Symbol)]
    if not isinstance(value, Piecewise) or len(parameters) != 1 or len(value.args) < 2:
        return value
    t = parameters[0]
    pairs = [pair for pair in value.args if isinstance(pair, ExprCondPair)]
    if len(pairs) != len(value.args) or not isinstance(pairs[-1].cond, BooleanTrue) or not is_unevaluated(pairs[-1].expr):
        return value
    general = pairs[-2]
    points = _nonzero_points(general.cond, t)
    if points is None or is_unevaluated(general.expr):
        return value
    cases: list[tuple[Expr, Boolean]] = []
    covered: list[Expr] = []
    for pair in pairs[:-2]:
        condition = pair.cond
        if not isinstance(condition, Eq) or condition.args[0] != t or is_unevaluated(pair.expr):
            return value
        point = condition.args[1]
        if not isinstance(point, Expr) or point.free_symbols:
            return value
        covered.append(point)
        cases.append((pair.expr, condition))
    for point in points:
        if point in covered:
            continue
        at_point = as_expr(g.subs(t, point))
        special = attempt(lambda: definite_integral(at_point, (x, a, b)), settings.timeout, native=True)
        if special is None or is_unevaluated(special) or special.has(x) or special.is_finite is not True:
            return value
        there = as_expr(general.expr.subs(t, point))
        if there != special:
            cases.append((special, eq(t, point)))
        covered.append(point)
    if not cases:
        return general.expr
    return piecewise(*cases, (general.expr, True))


def _agrees_on_every_side(value: Expr, g: Expr, x: Dummy, a: Expr, b: Expr) -> bool:
    """Whether ``value`` has the values of a quadrature of ``g`` over
    ``(a, b)`` at samples of the parameters on each side of 0 which their
    assumptions allow.

    The integral of ``(exp(t*x) - 1)/x`` over ``(0, 1)`` for a real ``t``
    came as ``Ei(t) - log(t) - EulerGamma``, which is right for a positive
    ``t`` only (``log(Abs(t))``; SymPy 1.14 answers the same): a closed
    form in a parameter is not taken where it was not compared."""
    from sympy_extras.core.logic import Boolean
    from sympy_extras.core.relational import gt, lt
    from sympy_extras.integrals.definite import verify_numerically
    parameters = sorted((s for s in g.free_symbols - {x} if isinstance(s, Symbol)), key=lambda s: s.name)
    undecided = [s for s in parameters if s.is_positive is None and s.is_negative is None]
    if len(undecided) > 3:
        return False
    for mask in range(2**len(undecided)):
        sides: list[Boolean] = []
        for i, s in enumerate(undecided):
            sides.append(gt(s, Integer(0)) if (mask >> i) & 1 else lt(s, Integer(0)))
        verdict = attempt(lambda: verify_numerically(value, g, x, a, b, sides, samples=2), settings.timeout,
                          native=True)
        if verdict is not True:
            return False
    return True


def _riemann_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """The Riemann sum of :func:`_moving_sum`."""
    data = _riemann_data(f, k, lower, upper, n)
    if data is None:
        return _riemann_sum_with_poles(f, k, lower, upper, n)
    value = _riemann_value(data)
    if value is None:
        # (an improper integral which diverges: a pole at an end)
        return None if data.proper else _riemann_sum_with_poles(f, k, lower, upper, n)
    return [_MovingSum(data.factor, value)]


def _riemann_sum_with_poles(f: Expr, k: Symbol, lower: Expr, upper: Expr, n: Symbol) -> Optional[list[_MovingSum]]:
    """The sums of ``factor(n)*g(k/n)/n`` over the points ``k/n`` from ``a
    + c/n`` to ``b - d/n`` when ``g`` has a pole at an end which the
    points keep off (``c > 0`` at ``a``, ``d > 0`` at ``b``) and is
    continuous elsewhere on ``[a, b]`` but for removable singularities:
    with the residues ``r`` at ``a`` and ``s`` at ``b``,

    ``h(x) = g(x) - r/(x - a) - s/(x - b)``

    has Riemann sums which tend to its integral, and the sums of the
    poles are those of the harmonic series: ``1/(k/n - a)/n = 1/(k - a*n)``
    over ``k - a*n = c, c + 1, ..., (b - a)*n - d`` is ``psi((b - a)*n - d
    + 1) - psi(c) = log(n) + log(b - a) - psi(c) + o(1)``, and likewise
    at ``b`` with the other sign. The sum is

    ``factor*((r - s)*log(n) + r*(log(b - a) - psi(c)) - s*(log(b - a) - psi(d)) + integral(h) + o(1))``.

    ``Sum(cos(k/n)/k, (k, 1, n))`` is ``log(n) + Ci(1) + o(1)``.

    A pole of the order ``m = 2, 3, 4`` likewise, its part ``r/(x -
    a)**m`` subtracted too (then those of the lower orders): its sums are
    ``n**(m - 1)`` times the sums of ``1/j**m`` over ``j = c, ..., N`` with
    ``N = (b - a)*n - d``, which are ``zeta(m, c) - zeta(m, N + 1)``, and
    ``zeta(m, N + 1) = N**(1 - m)/(m - 1) + O(N**(-m))`` (the tail of the
    series against its integral; [DLMF]_ 25.11.43), so that they are

    ``r*(zeta(m, c)*n**(m - 1) - (b - a)**(1 - m)/(m - 1)) + o(1)``

    (at ``b``, where ``x - b`` is negative, times ``(-1)**m``, with
    ``d``). ``Sum(n*cos(k/n)/k**2, (k, 1, n))`` is ``pi**2*n/6 - cos(1) -
    Si(1) + o(1)``.

    References
    ==========

    .. [DLMF] NIST Digital Library of Mathematical Functions, 25.11.43.
    """
    from sympy_extras.assumptions.analysis import _continuous_on
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.special.gamma_functions import digamma
    from sympy_extras.functions.special.zeta_functions import zeta
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.sets.sets import interval
    shape = _riemann_shape(f, k, lower, upper, n)
    if shape is None:
        return None
    factor, g, x, a, b = shape.factor, shape.g, shape.x, shape.a, shape.b
    if (b - a).is_positive is not True:
        return None
    below, above = (lower - a*n).expand(), (b*n - upper).expand()
    if any(not _is_real_number(m) or m.is_nonnegative is not True for m in (below, above)):
        return None
    h = g
    logarithm: Expr = Integer(0)
    constant: Expr = Integer(0)
    #: the coefficients of n**(m - 1), m = 2, 3, ...
    powers: dict[int, Expr] = {}
    for point, margin, side in ((a, below, 1), (b, above, -1)):
        if margin.is_positive is not True:
            continue
        direction = '+' if side == 1 else '-'
        order = 0
        for m in range(1, _MAX_POLE_ORDER + 1):
            leading = _coefficient_at(g, x, point, direction, m)
            if leading is not None:
                order = m if leading.is_zero is not True else 0
                break
        rest = g
        for m in range(order, 0, -1):
            coefficient = _coefficient_at(rest, x, point, direction, m)
            if coefficient is None:
                return None
            if coefficient.is_zero is True:
                continue
            part = coefficient/(x - point)**m
            rest = rest - part
            h = h - part
            if m == 1:
                logarithm = logarithm + side*coefficient
                constant = constant + side*coefficient*(log(b - a) - digamma(margin))
                continue
            signed = side**m*coefficient
            powers[m] = powers.get(m, Integer(0)) + signed*zeta(Integer(m), margin)
            constant = constant - signed*(b - a)**(1 - m)/(m - 1)
    if logarithm == 0 and constant == 0 and not powers:
        return None
    h = together(h).cancel()
    if attempt(lambda: _continuous_on(h, x, interval(a, b)), settings.timeout, native=True) is not True \
            and not _removable_singularities(h, x, a, b, below, above):
        return None
    value = _riemann_value(_RiemannData(Integer(1), h, x, a, b, True))
    if value is None:
        return None
    pieces = [_MovingSum(factor, value + constant)]
    if logarithm != 0:
        pieces.append(_MovingSum(factor*log(n), logarithm, True))
    for m in sorted(powers):
        if powers[m] != 0:
            pieces.append(_MovingSum(factor*n**(m - 1), powers[m], True))
    return pieces


#: the highest order of a pole at an end of a Riemann sum
_MAX_POLE_ORDER: Final[int] = 4


def _coefficient_at(g: Expr, x: Dummy, point: Expr, direction: str, m: int) -> Optional[Expr]:
    """The limit of ``(x - point)**m*g`` at ``point`` when it is a finite
    number, else ``None``."""
    from sympy_extras.core.limits import limit
    try:
        found = limit((x - point)**m*g, x, point, direction)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if isinstance(found, Limit) or found.has(x) or found.is_finite is not True:
        return None
    return found


def _improper_riemann_sum(g: Expr, x: Dummy, a: Expr, b: Expr, below: Expr, above: Expr) -> bool:
    """Whether the sums of ``g(k/n)/n`` over the points ``k/n`` from ``a +
    below/n`` to ``b - above/n`` tend to the improper integral of ``g``
    over ``(a, b)``, when that converges, by this sufficient condition:
    ``g`` is continuous on the interval without one end or both; the
    points keep the constant distance ``below/n`` (``above/n``), a
    positive number over ``n``, from an end which is left out, and stay
    inside at the other one; and ``g`` is monotone next to an end which
    is left out.

    Away from the ends the sums are Riemann sums of a continuous
    function. Next to the end ``a``, for a decreasing ``g`` (bounded
    below there, and positive after the subtraction of a constant), the
    terms after the first lie under the integral of ``g`` over the step
    before them and over the one over the step after them, and the first
    term ``g(a + c/n)/n`` tends to 0, because ``t*g(a + t)`` does for a
    monotone integrable ``g`` (``t*g(a + t)/2`` is at most the integral
    over ``(a + t/2, a + t)``): ``Sum(log(k/n)/n, (k, 1, n))`` tends to
    -1. The sums of ``1/k`` from 1 to ``n`` over ``n``... are not of this
    kind (the integral of ``1/x`` diverges, which the caller sees)."""
    from sympy_extras.assumptions.analysis import _continuous_on, sign_on
    from sympy_extras.sets.sets import interval
    step = Rational(1, 1000)
    if (b - a - 2*step).is_positive is not True:
        return False
    margins: list[Expr] = [below.expand(), above.expand()]
    if any(m.has(x) or not _is_real_number(m) or m.is_nonnegative is not True for m in margins):
        return False
    derivative = g.diff(x)
    for open_a, open_b in ((True, False), (False, True), (True, True)):
        if (open_a and margins[0].is_positive is not True) or (open_b and margins[1].is_positive is not True):
            continue
        domain = interval(a, b, open_a, open_b)
        if attempt(lambda: _continuous_on(g, x, domain), settings.timeout, native=True) is not True:
            continue
        monotone = True
        ends = ([interval(a, a + step, True, False)] if open_a else []) + \
            ([interval(b - step, b, False, True)] if open_b else [])
        for end in ends:
            signs = attempt(lambda: sign_on(derivative, x, end), settings.timeout, native=True)
            if signs is None or (1 in signs and -1 in signs):
                monotone = False
        if monotone:
            return True
    return False


def _is_real_number(e: Expr) -> bool:
    return bool(e.is_number) and e.is_real is True and not e.free_symbols


def _positive_sum(node: Expr, n: Symbol) -> Optional[bool]:
    """For ``Sum(f(k), (k, a, u(n)))`` of positive terms with ``u``
    growing by a positive integer at each step (the sum is positive and
    strictly increasing): whether it is known to be unbounded; ``None``
    for another sum."""
    from sympy_extras.concrete.convergence import is_convergent
    from sympy_extras.concrete.expr_with_limits import Sum
    if not isinstance(node, Sum) or len(node.limits) != 1:
        return None
    k, lower, upper = node.limits[0]
    f = node.function
    if k == n or lower.has(n) or f.has(n) or _has_sum(f) or lower.is_integer is not True:
        return None
    step = (as_expr(upper.subs(n, n + 1)) - upper).expand()
    if not isinstance(step, Integer) or step.p <= 0:
        return None
    j = Dummy('j', integer=True, nonnegative=True)
    if as_expr(f.subs(k, lower + j)).is_positive is not True:
        return None
    return attempt(lambda: is_convergent(f, k, None, lower), settings.timeout, native=True) is False


def _monotone_unbounded(den: Expr, n: Symbol) -> bool:
    """Whether ``den`` is known to be strictly monotone from some point on
    and unbounded, what the theorem of Stolz and Cesàro asks of the
    denominator: a function of exponentials and logarithms which tends to
    an infinity (:func:`_is_exp_log`), times sums of positive terms
    (:func:`_positive_sum`); without the former, a constant which is not
    zero times such sums, one of them divergent."""
    plain: list[Expr] = []
    unbounded = False
    for factor in Mul.make_args(den):
        if not _has_sum(factor):
            plain.append(factor)
            continue
        base, exponent = factor.as_base_exp()
        if not isinstance(exponent, Integer) or exponent.p <= 0:
            return False
        verdict = _positive_sum(base, n)
        if verdict is None:
            return False
        unbounded = unbounded or verdict
    rest = mul(*plain)
    if not rest.has(n):
        return unbounded and not rest.free_symbols and rest.is_real is True and rest.is_zero is False
    if not _is_exp_log(rest, n):
        return False
    return isinstance(_limit_inf(rest, n), (Infinity, NegativeInfinity))


def _has_unreplaced(expr: Expr, n: Symbol) -> bool:
    """Whether a sum with a replaced one inside is left."""
    from sympy_extras.concrete.expr_with_limits import Sum
    return any(any(isinstance(s, Dummy) and s.name == 's' for s in node.free_symbols) for node in expr.atoms(Sum))


def _by_monomials(p: Expr, constants: list[Dummy], n: Symbol) -> Optional[dict[Expr, Expr]]:
    """The polynomial ``p`` in the constants as its coefficients, functions
    of ``n``, by monomial; ``None`` when it is not one."""
    found: dict[Expr, Expr] = {}
    for term in Add.make_args(p.expand()):
        coefficient, monomial = term.as_independent(*constants, as_Add=False)
        if monomial.has(n) or monomial.is_polynomial(*constants) is not True:
            return None
        found[monomial] = found.get(monomial, Integer(0)) + coefficient
    return {m: c for m, c in found.items() if c != 0}


def _constant_sign(e: Expr, values: dict[Dummy, Expr]) -> int:
    """The sign (1, -1) of an expression in the constants which is not
    zero at their values, 0 when it is not known."""
    if e.is_positive is True:
        return 1
    if e.is_negative is True:
        return -1
    rules: dict[Basic, Basic] = {constant: value for constant, value in values.items()}
    value = attempt(lambda: reliable_value(as_expr(e._xreplace_evaluated(rules)), 15), settings.timeout, native=True)
    if value is None or value.is_real is not True:
        return 0
    return 1 if value.is_positive is True else -1 if value.is_negative is True else 0


def _is_finite_limit(found: Optional[Expr], n: Symbol) -> bool:
    return (found is not None and not isinstance(found, AccumBounds) and not found.has(n)
            and found.is_number and found.is_finite is True)


def _limit_with_constants(sums: _Sums, n: Symbol, trials: int, depth: int) -> Optional[Expr]:
    """The limit of an expression whose convergent sums are replaced by
    constants ``s`` (their partial sums are ``s + o(1)``), ``None`` when
    it is not found.

    The expression must be a quotient of polynomials in the constants
    whose coefficients, functions of ``n``, have finite limits after
    division by one coefficient of the denominator, the limit of the
    denominator not zero at the infinite sums: the limit is then the
    quotient of the limits (the limit of a sum, a product and a quotient
    of convergent sequences). ``n*(Sum(1/k**2, (k, 1, n)) - pi**2/6)``,
    whose limit -1 comes from the speed of convergence, has an infinite
    coefficient and is not found. One term with an infinite coefficient
    over one term is the infinity of the sign of the quotient of the
    monomials.
    """
    constants = sorted(sums.values, key=lambda s: s.dummy_index)
    values: dict[Basic, Basic] = {constant: value for constant, value in sums.values.items()}
    numerator, denominator = sums.expr.as_numer_denom()
    top = _by_monomials(numerator, constants, n)
    bottom = _by_monomials(denominator, constants, n)
    if top is None or bottom is None or not bottom:
        return None
    if not top:
        return Integer(0)
    normalisers: list[Expr] = []
    for coefficient in bottom.values():
        if coefficient not in normalisers:
            normalisers.append(coefficient)
    for normaliser in normalisers:
        above: list[Expr] = []
        below: list[Expr] = []
        finite = True
        for target, source in ((above, top), (below, bottom)):
            for monomial, coefficient in source.items():
                quotient = coefficient/normaliser
                found = quotient if not quotient.has(n) else _limit_seq_of(quotient, n, trials, depth + 1)
                if found is None or not _is_finite_limit(found, n):
                    finite = False
                    break
                target.append(found*monomial)
            if not finite:
                break
        if not finite:
            continue
        limit_below = add(*below)
        if limit_below.is_zero is not False and _constant_sign(limit_below, sums.values) == 0:
            continue
        return as_expr((add(*above)/limit_below)._xreplace_evaluated(values))
    if len(bottom) == 1:
        # one term with an infinite coefficient, the others with finite ones (log(n) + s, the sums of
        # cos(k/n)/k: the sums with a pole at an end of the points k/n)
        (m2, c2), = bottom.items()
        infinite: list[tuple[Expr, Expr]] = []
        for m1, c1 in top.items():
            found = _limit_seq_of(c1/c2, n, trials, depth + 1)
            if isinstance(found, (Infinity, NegativeInfinity)):
                infinite.append((m1, found))
            elif found is None or not _is_finite_limit(found, n):
                return None
        if len(infinite) == 1:
            m1, found = infinite[0]
            sign = _constant_sign(m1, sums.values)*_constant_sign(m2, sums.values)
            if sign != 0:
                return found if sign > 0 else -found
    return None


def _asymptotic_factors(expr: Expr, n: Symbol, depth: int) -> Optional[Expr]:
    """``expr`` with every factor ``Sum(f(k), (k, a, n))`` replaced by an
    asymptotically equivalent ``c*f(n)``, ``None`` when a sum is not a
    factor (or a power of one with a constant exponent) or has no such
    equivalent.

    When the quotient of consecutive terms ``f(n + 1)/f(n)`` tends to
    ``r`` with ``|r| > 1``, the quotient of the sum and its last term,
    ``sum(f(n - j)/f(n), j = 0..n - a)``, tends to the geometric series
    ``r/(r - 1)`` (to 1 for an infinite ``r``): the theorem of Stolz and
    Cesàro for a sum of geometric growth. Equivalent factors may replace
    each other in a product, not in a sum.
    """
    from sympy_extras.concrete.expr_with_limits import Sum
    if not _has_sum(expr):
        return expr
    if isinstance(expr, Mul):
        factors: list[Expr] = []
        for a in expr.args:
            if not isinstance(a, Expr):
                return None
            factor = _asymptotic_factors(a, n, depth)
            if factor is None:
                return None
            factors.append(factor)
        return mul(*factors)
    if isinstance(expr, Pow):
        if expr.exp.has(n) or _has_sum(expr.exp):
            return None
        base = _asymptotic_factors(expr.base, n, depth)
        return None if base is None else base**expr.exp
    if isinstance(expr, Sum) and len(expr.limits) == 1:
        k, lower, upper = expr.limits[0]
        f = expr.function
        if upper != n or lower.has(n) or f.has(n) or _has_sum(f):
            return None
        # not SymPy's: a function of frac(alpha*k + beta) has the mean of the function over [0, 1) (Weyl), and the
        # sum is that mean times the number of terms, when the mean is not 0
        mean = _mean_of_fractional_parts(f, k)
        if mean is not None:
            return mean*(n - lower + 1) if mean.is_zero is False else None
        last = as_expr(f.subs(k, n))
        ratio = _limit_inf((as_expr(f.subs(k, n + 1))/last).gammasimp(generic=True), n)
        if ratio is None:
            return None
        if isinstance(ratio, (Infinity, NegativeInfinity)):
            return last
        if not ratio.is_number or (abs_(ratio) - 1).is_positive is not True:
            return None
        c = ratio/(ratio - 1)
        return c*last
    return None


class _Affine:
    """``constant + sum(coefficients[s]*s)`` for the sums ``s``."""

    def __init__(self, constant: Expr, coefficients: dict[Expr, Expr]) -> None:
        self.constant: Final[Expr] = constant
        self.coefficients: Final[dict[Expr, Expr]] = coefficients

    def main(self, values: dict[Expr, Expr]) -> Expr:
        return add(self.constant, *[c*values[s] for s, c in self.coefficients.items()])


def _affine_in(e: Expr, nodes: list[Expr]) -> Optional[_Affine]:
    """``e`` as an affine function of the ``nodes`` (each term of the
    expanded ``e`` with at most one of them, as a factor), ``None`` when it
    is not."""
    from sympy_extras.core.function import expand
    constant: list[Expr] = []
    coefficients: dict[Expr, list[Expr]] = {}
    for term in Add.make_args(expand(e)):
        found: Optional[Expr] = None
        rest: list[Expr] = []
        for factor in Mul.make_args(term):
            if factor in nodes and found is None:
                found = factor
            elif any(factor.has(node) for node in nodes):
                return None
            else:
                rest.append(factor)
        if found is None:
            constant.append(term)
        else:
            coefficients.setdefault(found, []).append(mul(*rest))
    return _Affine(add(*constant), {node: add(*terms) for node, terms in coefficients.items()})


def _tends_to_zero(e: Expr, n: Symbol) -> bool:
    found = _limit_inf(e, n)
    return found is not None and found.is_zero is True


def _limit_by_euler_maclaurin(expr: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of a quotient of affine functions of sums ``Sum(f(k), (k,
    a, u(n)))`` (``f`` free of ``n``, ``u`` tending to infinity) by the
    expansions of the sums with their constants
    (:func:`~sympy_extras.series.eulermaclaurin.sum_expansion`):
    ``Sum(log(k), (k, 1, n)) - n*log(n) + n - log(n)/2`` tends to
    ``log(2*pi)/2``. With ``S = T + R``, ``|R| <= K*b`` (``T`` the expansion,
    ``b`` the order of its remainder) and ``E = U/V``, the limit of the
    expansions ``U_T/V_T`` is that of ``E`` when the coefficients of the
    sums times ``b`` are ``o(V_T)`` (``o(U_T)`` and ``o(V_T)`` for an infinite
    limit); else the expansions are taken to higher orders. ``None`` when
    a sum is not of this form or the limit is not found."""
    from sympy_extras.concrete.expr_with_limits import Sum
    nodes: list[Expr] = []
    for node in expr.atoms(Sum):
        if not isinstance(node, Sum) or not node.has(n):
            continue
        if len(node.limits) != 1:
            return None
        k, lower, upper = node.limits[0]
        if node.function.has(n) or lower.has(n) or not isinstance(lower, Integer) or _has_sum(node.function) \
                or not isinstance(_limit_inf(upper, n), Infinity) or upper.free_symbols != {n}:
            return None
        nodes.append(node)
    if not nodes:
        return None
    # first with symbols for the constants (whose sums take time): a limit free of them does not need them. The
    # sum of a convergent series up to oo is the constant of the expansion of its partial sums: the same symbol
    first = 1
    for first in (1, 3, 6):
        step, found = _euler_maclaurin_attempt(expr, n, nodes, first, True)
        if step == 'found':
            return found
        if step == 'stop':
            return None
        if step == 'constant':
            break
    # the infinite sums in their closed forms, as in the constants of the expansions (which then cancel)
    from sympy_extras.series.eulermaclaurin import infinite_sum
    constants: dict[Basic, Basic] = {}
    for node in expr.atoms(Sum):
        if isinstance(node, Sum) and not node.has(n) and len(node.limits) == 1:
            k, lower, upper = node.limits[0]
            if isinstance(upper, Infinity):
                closed = infinite_sum(node.function, k, lower)
                if not closed.has(Sum):
                    constants[node] = closed
    if constants:
        expr = as_expr(expr._xreplace_evaluated(constants))
    for order in (1, 3, 6):
        if order < first:
            continue
        step, found = _euler_maclaurin_attempt(expr, n, nodes, order, False)
        if step == 'found':
            return found
        if step == 'stop':
            return None
    return None


def _euler_maclaurin_attempt(expr: Expr, n: Symbol, nodes: list[Expr], order: int,
                             symbolic: bool) -> tuple[str, Optional[Expr]]:
    """One attempt of :func:`_limit_by_euler_maclaurin` with the expansions
    to ``order`` (with symbols for their constants when ``symbolic``):
    ``('found', limit)``, ``('next', None)`` when the remainders are not
    proved negligible (higher orders may do), ``('constant', None)`` when
    the limit depends on the symbols of the constants, ``('stop', None)``."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.series.eulermaclaurin import sum_expansion
    values: dict[Expr, Expr] = {}
    bounds: dict[Expr, Expr] = {}
    # the unevaluated sums of the constants converge (the summands less their divergent parts)
    convergent: set[Basic] = set()
    placeholders: list[Expr] = []
    whole: dict[Basic, Basic] = {}
    for node in nodes:
        if not isinstance(node, Sum):
            return ('stop', None)
        k, lower, upper = node.limits[0]
        placeholder = Dummy('C', real=True) if symbolic else None
        expansion = sum_expansion(node.function, k, lower, upper, order, placeholder)
        if expansion is None:
            return ('stop', None)
        if placeholder is not None:
            placeholders.append(placeholder)
            if expansion.convergent:
                whole[Sum(node.function, (k, lower, Infinity()))] = placeholder
        values[node] = expansion.truncated()
        convergent |= expansion.constant.atoms(Sum)
        bounds[node] = ZERO if expansion.exact else expansion.bound()
    if whole:
        expr = as_expr(expr._xreplace_evaluated(whole))
    numerator, denominator = expr.as_numer_denom()
    top = _affine_in(numerator, nodes)
    bottom = _affine_in(denominator, nodes)
    if top is None or bottom is None:
        return ('stop', None)
    u_t, v_t = top.main(values), bottom.main(values)
    result = _limit_inf(u_t/v_t, n)
    if symbolic and (result is None or any(result.has(c) for c in placeholders)):
        return ('constant', None)
    if result is None or result.has(AccumBounds) or result.has(n):
        return ('stop', None)
    errors = [c*bounds[s] for s, c in top.coefficients.items() if bounds[s] != 0]
    errors_below = [c*bounds[s] for s, c in bottom.coefficients.items() if bounds[s] != 0]
    if isinstance(result, (Infinity, NegativeInfinity)):
        if all(_tends_to_zero(r/u_t, n) for r in errors) and all(_tends_to_zero(r/v_t, n) for r in errors_below):
            return ('found', result)
    elif _is_finite_number(result, frozenset(convergent)):
        if all(_tends_to_zero(r/v_t, n) for r in errors + errors_below):
            return ('found', result)
    else:
        return ('stop', None)
    return ('next', None)


def _is_finite_number(e: Expr, convergent: frozenset[Basic] = frozenset()) -> bool:
    """Whether ``e`` is a finite number: known to be, or a constant without
    infinities whose unevaluated sums and products are among the
    ``convergent`` ones (a derivative of ``zeta`` at a point, a ``Subs``, is
    not known finite to the core, nor a number)."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    if e.is_finite is True:
        return True
    if e.free_symbols or e.has(Infinity, NegativeInfinity, ComplexInfinity, NaN, AccumBounds):
        return False
    return all(node in convergent for node in e.atoms(Sum, Product))


def _limit_by_product_expansions(expr: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of a product of powers (constant exponents) of products
    ``Product(f(k), (k, a, u(n)))`` of positive factors and of other
    factors, by the expansions of the products
    (:func:`~sympy_extras.series.eulermaclaurin.product_expansion`): each is
    ``P = F*(1 + e)`` with ``e`` tending to 0, so that the limit is that of
    the expression with ``F``. ``None`` when it is not of this form."""
    from sympy_extras.concrete.expr_with_limits import Product, Sum
    from sympy_extras.series.eulermaclaurin import product_expansion
    rules: dict[Basic, Basic] = {}
    # the unevaluated sums and products of the constants converge
    convergent: set[Basic] = set()
    for factor in Mul.make_args(expr):
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE_)
        if not base.has(Product):
            continue
        if not isinstance(base, Product) or exponent.has(n) or exponent.free_symbols or len(base.limits) != 1:
            return None
        k, lower, upper = base.limits[0]
        if base.function.has(n) or not isinstance(lower, Integer) or upper.free_symbols != {n} \
                or not isinstance(_limit_inf(upper, n), Infinity):
            return None
        point = Dummy('N', positive=True)
        expansion = product_expansion(base.function, k, lower, point, 1)
        if expansion is None:
            return None
        rules[base] = as_expr(expansion.prefactor().subs(point, upper))
        convergent |= expansion.constant.atoms(Sum, Product)
    if not rules:
        return None
    replaced = as_expr(expr._xreplace_evaluated(rules))
    if replaced.has(Product):
        return None
    found = _limit_inf(replaced, n)
    if found is None or found.has(AccumBounds) or found.has(n) or not (_is_finite_number(found, frozenset(convergent))
                                                                         or isinstance(found, (Infinity, NegativeInfinity))):
        return None
    return found


def _mean_of_fractional_parts(f: Expr, k: Symbol) -> Optional[Expr]:
    """The mean over the integers ``k`` of ``f = F(frac(alpha*k + beta))``,
    ``F`` a polynomial, ``alpha`` and ``beta`` real: with an irrational
    ``alpha`` (a symbol counts as irrational) the values of the fractional
    part are equidistributed in ``[0, 1)`` (Weyl) and the mean is the
    integral of ``F`` over ``[0, 1]``; with ``alpha = p/q`` the mean of the
    ``q`` values of a period. ``None`` for another summand."""
    from sympy_extras.functions.elementary.integers import Frac, frac
    nodes = [node for node in f.atoms(Frac) if isinstance(node, Frac)]
    if len(nodes) != 1:
        return None
    argument = as_expr(nodes[0].args[0])
    alpha = argument.diff(k)
    beta = as_expr(argument.subs(k, Integer(0)))
    if alpha.has(k) or beta.has(k) or alpha.is_extended_real is not True or beta.is_extended_real is not True \
            or alpha.is_zero is not False or (argument - alpha*k - beta).expand() != 0:
        return None
    t = Dummy('t', real=True)
    polynomial = as_expr(f._xreplace_evaluated({nodes[0]: t}))
    if polynomial.has(k) or polynomial.is_polynomial(t) is not True:
        return None
    if isinstance(alpha, Rational):
        values = [as_expr(polynomial.subs(t, frac(alpha*j + beta))) for j in range(alpha.q)]
        return add(*values)/alpha.q
    if alpha.is_rational is True:
        return None
    from sympy_extras.polys.polytools import Poly
    coefficients = Poly(polynomial, t).all_coeffs()[::-1]
    return add(*[c/(i + 1) for i, c in enumerate(coefficients)])


def _trigonometric_sum(f: Expr, k: Symbol, lower: Expr, upper: Expr) -> Optional[Expr]:
    """The closed form of ``Sum(f, (k, lower, upper))`` (integer limits,
    ``lower <= upper + 1``) for a polynomial ``f`` in sines and cosines of
    ``alpha*k + beta`` with real numbers ``alpha``: the products are
    written as sums (``TR8``), and with ``N = upper - lower + 1`` terms

    ``sum(cos(alpha*k + beta)) = sin(alpha*N/2)*cos(alpha*(lower + upper)/2 + beta)/sin(alpha/2)``

    and the same with ``sin`` in the place of ``cos`` (Lagrange's
    identities: the real and the imaginary part of a geometric sum),
    where ``sin(alpha/2)`` is not zero. ``None`` when ``f`` is not of
    this form."""
    from sympy_extras.simplify.fu import TR8
    count = upper - lower + 1
    total: list[Expr] = []
    for term in Add.make_args(TR8(f).expand()):
        coefficient, wave = term.as_independent(k, as_Add=False)
        if wave == 1:
            total.append(coefficient*count)
            continue
        if not isinstance(wave, (Sin, Cos)):
            return None
        argument = as_expr(wave.args[0])
        alpha = argument.diff(k)
        beta = as_expr(argument.subs(k, 0))
        if alpha.free_symbols or alpha.is_real is not True or k in beta.free_symbols:
            return None
        if (argument - alpha*k - beta).expand() != 0:
            return None
        half = sin(alpha/2)
        if half.is_zero is not False:
            return None
        middle = alpha*(lower + upper)/2 + beta
        phase = sin(middle) if isinstance(wave, Sin) else cos(middle)
        total.append(coefficient*sin(alpha*count/2)*phase/half)
    return add(*total)


def _with_trigonometric_sums(expr: Expr) -> Expr:
    """``expr`` with the sums of :func:`_trigonometric_sum` in closed
    form: the summation has none for ``Sum(cos(k), (k, 1, n))``, a bounded
    sequence, and the differences of ``Sum(sin(k)**2, (k, 1, n))/n`` have
    no limit although the sequence has one (a Cesàro mean)."""
    from sympy_extras.concrete.expr_with_limits import Sum
    rules: dict[Basic, Basic] = {}
    for node in expr.atoms(Sum):
        if not isinstance(node, Sum) or len(node.limits) != 1 or not node.function.has(Sin, Cos):
            continue
        k, lower, upper = node.limits[0]
        if lower.is_integer is not True or upper.is_integer is not True or lower.has(k) or upper.has(k):
            continue
        if (upper - lower + 1).is_nonnegative is not True:
            continue
        closed = _trigonometric_sum(node.function, k, lower, upper)
        if closed is not None:
            rules[node] = closed
    return as_expr(expr._xreplace_evaluated(rules)) if rules else expr


def _is_exp_log(e: Expr, n: Symbol, parameters: bool = False) -> bool:
    """Whether ``e`` is built from ``n`` and constants by sums, products,
    powers with a constant exponent or a constant positive base,
    exponentials and logarithms: such functions form a Hardy field (every
    one of them, and its difference ``e(n + 1) - e(n)``, has a constant
    sign from some point on). With ``parameters`` the constants may have
    symbols known to be real: the function is one of the field at every
    value of them, and the point depends on the value."""
    from sympy_extras.functions.elementary.exponential import Exp, Log
    if not e.has(n):
        return (parameters or not e.free_symbols) and e.is_real is True
    if e == n:
        return True
    if isinstance(e, (Add, Mul)):
        return all(isinstance(a, Expr) and _is_exp_log(a, n, parameters) for a in e.args)
    if isinstance(e, Pow):
        if not e.exp.has(n):
            if not (e.exp.is_real is True and (parameters or not e.exp.free_symbols)
                    and _is_exp_log(e.base, n, parameters)):
                return False
            return isinstance(e.exp, Integer) or _tends_to_positive(e.base, n)
        return (not e.base.has(n) and e.base.is_positive is True and (parameters or not e.base.free_symbols)
                and _is_exp_log(e.exp, n, parameters))
    if isinstance(e, Exp):
        argument = e.args[0]
        return isinstance(argument, Expr) and _is_exp_log(argument, n, parameters)
    if isinstance(e, Log):
        # a real logarithm: log(-n) is not one
        argument = e.args[0]
        return (isinstance(argument, Expr) and _is_exp_log(argument, n, parameters)
                and _tends_to_positive(argument, n))
    return False


def _tends_to_positive(e: Expr, n: Symbol) -> bool:
    """Whether the limit of ``e`` is a positive number or ``oo``: a
    function of a Hardy field is then positive from some point on."""
    found = _limit_inf(e, n)
    if found is None:
        return False
    return isinstance(found, Infinity) or (not found.has(n) and found.is_positive is True)


def _stolz_cesaro(expr: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of ``g(n)*Sum(f(k), (k, a, n))**p`` (``p`` a rational
    number; positive terms ``f`` unless ``p`` is 1 or -1) by the theorem
    of Stolz and Cesàro on the sum against ``b(n) = g(n)**(-1/p)``: when
    ``b`` is strictly monotone from some point on and unbounded, and
    ``f(n + 1)/(b(n + 1) - b(n))`` has the limit ``L``, finite or not,
    the quotient of the sum and ``b`` has the limit ``L``, and the
    expression is its power ``p``. ``b`` is asked to be a function of
    exponentials and logarithms which tends to an infinity: it is then
    strictly monotone from some point on (:func:`_is_exp_log`). ``None``
    when this does not apply.

    The differences of the numerator and of the denominator of
    ``log(n)*Sum(1/log(k + 1), (k, 1, n))/n`` as they stand, ``log(n)*Sum``
    and ``n``, have the sum again: the limit, 1, was not found."""
    from sympy_extras.concrete.expr_with_limits import Sum
    sums: list[Expr] = []
    others: list[Expr] = []
    power: Rational = Integer(1)
    for factor in Mul.make_args(expr):
        base, exponent = factor.as_base_exp()
        if isinstance(base, Sum) and isinstance(exponent, Rational) and exponent.p != 0:
            sums.append(base)
            power = exponent
        elif _has_sum(factor):
            return None
        else:
            others.append(factor)
    if len(sums) != 1:
        return None
    total = sums[0]
    if not isinstance(total, Sum) or len(total.limits) != 1:
        return None
    k, lower, upper = total.limits[0]
    f = total.function
    if upper != n or lower.has(n) or f.has(n) or _has_sum(f):
        return None
    # the sum against b: g*Sum**p is (Sum/b)**p with b = g**(-1/p)
    rest = mul(*others)
    plain = power == 1 or power == -1
    b = rest**(-1/power)
    # with real parameters in the constants (Sum(k**a, (k, 1, n))/n**(a + 1) for a symbol a > -1): the
    # limits below are found under their assumptions or not at all
    if not _is_exp_log(b, n, parameters=True):
        return None
    at_infinity = _limit_inf(b, n)
    if not isinstance(at_infinity, (Infinity, NegativeInfinity)):
        return None
    if not plain and not (isinstance(at_infinity, Infinity) and f.is_positive is True and lower.is_integer is True):
        # another power is that of a positive quotient
        return None
    quotient = as_expr(f.subs(k, n + 1))/(as_expr(b.subs(n, n + 1)) - b)
    found = _limit_inf(quotient, n)
    if found is None or isinstance(found, Limit) or found.has(n) or found.has(AccumBounds):
        # bounds of the quotient are no limit (oo*sign(AccumBounds(0, 2)) for Sum(sin(k)**2, (k, 1, n))/sqrt(n))
        return None
    if power == 1:
        return found
    if isinstance(found, (Infinity, NegativeInfinity)):
        if power.p < 0:
            return Integer(0)
        return found if plain else None if isinstance(found, NegativeInfinity) else found
    if found.is_number and found.is_finite is True and (found.is_positive is True or (plain and found.is_zero is False)):
        return found**power
    if not plain and found.is_zero is True:
        # a positive quotient which tends to 0
        return Integer(0) if power.p > 0 else Infinity()
    return None


def _fourier_series(expr: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of ``Sum(f(k), (k, a, n))`` by itself when it is a
    trigonometric series with a closed form
    (:func:`~sympy_extras.concrete.fouriersums.fourier_series_sum`):
    ``Sum(cos(k*x)/k, (k, 1, n))`` tends to ``-log(2*abs(sin(x/2)))``, and
    to infinity where ``x`` is a multiple of ``2*pi``. ``None`` for
    another expression."""
    from sympy_extras.concrete.expr_with_limits import Sum
    from sympy_extras.concrete.fouriersums import fourier_series_sum
    if not isinstance(expr, Sum) or len(expr.limits) != 1:
        return None
    k, lower, upper = expr.limits[0]
    if upper != n or expr.function.has(n) or k == n:
        return None
    return fourier_series_sum(expr.function, k, lower)


def _limit_of_closed_form(closed: Expr, n: Symbol) -> Optional[Expr]:
    """The limit of ``closed``, a closed form of sums, with its polygamma
    functions of an argument which tends to ``-oo`` written by
    :func:`_polygamma_at`; ``None`` when one of them is not (their limit
    was taken as that of ``log``: the closed form of ``Sum(n/((k + n)*(k -
    n + 1/3)), (k, 1, 2*n))``, with ``polygamma(0, 4/3 - n)``, gave
    ``-log(3)/2`` without the term ``sqrt(3)*pi/6`` of the pole at ``k = n -
    1/3``)."""
    from sympy_extras.functions.special.gamma_functions import DiGamma, PolyGamma, TriGamma
    rules: dict[Basic, Basic] = {}
    for node in closed.atoms(PolyGamma, DiGamma, TriGamma):
        if not node.has(n):
            continue
        if isinstance(node, PolyGamma):
            order, argument = as_expr(node.args[0]), as_expr(node.args[1])
        elif isinstance(node, (DiGamma, TriGamma)):
            order, argument = Integer(0 if isinstance(node, DiGamma) else 1), as_expr(node.args[0])
        else:
            continue
        form = _real_linear(argument, n)
        if form is not None and form[0].is_positive is True:
            continue
        if not isinstance(order, Integer) or order.p < 0:
            return None
        reflected = _polygamma_at(order.p, argument, n)
        if reflected is None:
            return None
        rules[node] = reflected
    if rules:
        closed = as_expr(closed._xreplace_evaluated(rules))
    return _limit_inf(closed, n)


# PORTED FROM SYMPY: sympy/series/limitseq.py:_limit_seq
def _summed(expr: Expr) -> Expr:
    """``expr.doit()``, or ``expr`` when the summation meets a domain of
    polynomials which is not ported (a term with ``sqrt(2)`` in a shift:
    ``CoercionFailed`` came out of ``limit_seq``)."""
    from sympy_extras.polys.polyerrors import BasePolynomialError
    try:
        return as_expr(expr.doit())
    except BasePolynomialError:
        return expr


def _root_by_ratio(expr: Expr, n: Symbol, trials: int, depth: int) -> Optional[Expr]:
    """The limit of ``a(n)**x(n)`` with ``n*x(n)`` tending to a number
    ``c`` (not 0) and ``a(n) > 0``, by the quotients of consecutive terms:
    when ``a(n + 1)/a(n)`` tends to ``r``, ``a(n)**(1/n)`` tends to ``r``
    (Cauchy's theorem on the n-th roots, d'Alembert's quotients), and the
    sequence to ``r**c``. ``None`` when it is not of this form or the
    limit of the quotients is not found. The quotient of gamma functions
    loses the exponential of ``loggamma`` which made Gruntz's algorithm give
    ``oo`` for ``(n**n/n!)**(1/n)``, whose limit is ``E``."""
    if not isinstance(expr, Pow) or not expr.exp.has(n) or not expr.base.has(n) or expr.base.is_positive is not True:
        return None
    c = _limit_inf(n*expr.exp, n)
    if c is None or not c.is_number or c.is_finite is not True or c.is_zero is not False:
        return None
    a = expr.base
    ratio = (as_expr(a.subs(n, n + 1))/a).gammasimp(generic=True)
    r = _limit_seq_of(ratio, n, trials, depth + 1)
    if r is None or r.has(AccumBounds) or r.is_number is not True or r.is_extended_nonnegative is not True:
        return None
    if isinstance(r, Infinity):
        return r if c.is_positive is True else Integer(0) if c.is_negative is True else None
    if r.is_zero is True:
        return Integer(0) if c.is_positive is True else Infinity() if c.is_negative is True else None
    return r**c


def _limit_seq(expr: Expr, n: Symbol, trials: int, depth: int) -> Optional[Expr]:
    if not _has_sum(expr) and expr.has(Gamma):
        # not SymPy's: n-th roots of gamma functions by the quotients of consecutive terms
        root = _root_by_ratio(expr, n, trials, depth)
        if root is not None:
            return root
    if _has_sum(expr):
        # not SymPy's: a trigonometric series by itself, with the cases where it diverges
        series = _fourier_series(expr, n)
        if series is not None:
            return series
        # the sums which are factors by their last terms
        equivalent = _asymptotic_factors(expr, n, depth)
        if equivalent is not None and not _has_sum(equivalent):
            result = _limit_inf(equivalent.gammasimp(generic=True), n)
            if result is not None:
                return result
        # and the sums with a closed form
        closed = _summed(_with_trigonometric_sums(expr))
        if not _has_sum(closed):
            result = _limit_of_closed_form(closed, n)
            if result is not None:
                return result
        # not SymPy's: the sums by their Euler-Maclaurin expansions, with their constants (zeta values,
        # Stieltjes constants, derivatives of zeta)
        result = _limit_by_euler_maclaurin(expr, n)
        if result is not None:
            return result
        # and the convergent sums are constants in the limit. The quotient of the differences
        # below is the limit only when the denominator is unbounded (Stolz and Cesàro): on a quotient
        # of convergent sums it gave the limit of the quotient of their terms (oo for
        # Sum(1/k**2)/Sum(1/k**3); SymPy's too), so that nothing else is tried on them
        sums = _split_sums(expr, n)
        if sums.values or (sums.expr != expr and not _has_sum(sums.expr)):
            # (every sum may be replaced by a closed form without a constant: _polygamma_sum)
            return None if sums.undecided else _limit_with_constants(sums, n, trials, depth)
        # and a sum which is the only one, a factor, against the rest
        result = _stolz_cesaro(expr, n)
        if result is not None:
            return result
    # the quotient of the differences of an expression with sums is its limit when the denominator
    # is strictly monotone and unbounded and the quotient has a limit (Stolz and Cesàro): the former is
    # established first (a sum may converge), and bounds of the quotient are not taken for the latter
    # (Sum(sin(k)**2, (k, 1, n))/n, whose limit is 1/2, has the differences sin(n + 1)**2)
    differenced = False
    for _ in range(trials):
        if not _has_sum(expr):
            result = _limit_of_closed_form(expr, n)
            if result is not None:
                return None if differenced and result.has(AccumBounds) else result

        num, den = expr.as_numer_denom()
        if not den.has(n) or not num.has(n):
            result = _limit_of_closed_form(_summed(expr), n)
            if result is not None:
                return result
            return None

        if _has_sum(expr):
            if not _monotone_unbounded(den, n):
                return None
            differenced = True
        else:
            # not SymPy's: nor without sums when the denominator is bounded: fibonacci(n)**(1/n) has the
            # numerator (GoldenRatio**(2*n) + 1)**(1/n) and the denominator ((2*GoldenRatio - 1)*
            # GoldenRatio**n)**(1/n), which tends to GoldenRatio, and its limit was 0, that of the
            # quotient of the differences (SymPy has the same)
            bound = _limit_inf(den, n)
            if bound is not None and bound.is_finite is True:
                return None
        num, den = difference_delta(num.expand(), n), difference_delta(den.expand(), n)
        expr = (num/den).gammasimp(generic=True)

        if not _has_sum(expr):
            result = _limit_of_closed_form(expr, n)
            if result is not None:
                return None if differenced and result.has(AccumBounds) else result

        num, den = expr.as_numer_denom()

        dominant_num = _dominant(num, n, depth)
        if dominant_num is None:
            return None

        dominant_den = _dominant(den, n, depth)
        if dominant_den is None:
            return None

        expr = (dominant_num/dominant_den).gammasimp(generic=True)
    return None


#: a sequence is not split into more classes of its index than this
_MAX_CLASSES: Final[int] = 24


def _same_value(a: Expr, b: Expr) -> bool:
    """Whether two limits are the same number: equal, or with a difference
    which simplifies to 0 (the even and the odd terms of
    ``fibonacci(n + 1)/fibonacci(n)`` both tend to ``GoldenRatio``, written
    in two ways; they gave accumulation bounds with equal ends, found by
    the Rust port)."""
    if a == b:
        return True
    if isinstance(a, AccumBounds) or isinstance(b, AccumBounds) or a.is_comparable is not True \
            or b.is_comparable is not True:
        return False
    from sympy_extras.simplify.simplify import simplify
    return simplify(add(a, mul(Integer(-1), b))) == 0


def _bounds_of_the_classes(values: list[Expr]) -> Optional[Expr]:
    """The limit of a sequence whose classes of the index have the
    limits ``values``: the common one, else the bounds of all of them
    (bounds of a class included); ``None`` when they are not compared."""
    if all(value == values[0] for value in values):
        return values[0]
    if all(_same_value(value, values[0]) for value in values):
        from sympy_extras.simplify.simplify import simplify
        return simplify(values[0])
    lows: list[Expr] = []
    highs: list[Expr] = []
    for value in values:
        low, high = (value.min, value.max) if isinstance(value, AccumBounds) else (value, value)
        if low.is_comparable is not True or high.is_comparable is not True:
            return None
        lows.append(low)
        highs.append(high)
    return accum_bounds(min_(*lows), max_(*highs))


def _products_evaluated(e: Expr, n: Symbol) -> Expr:
    """``e`` with the products over a range which depends on ``n`` in
    their closed forms where they have one (``Product(1 + k/n, (k, 1, n))``
    is ``RisingFactorial(n + 1, n)/n**n``: its n-th root is then found by
    the quotients of consecutive terms, :func:`_root_by_ratio`)."""
    from sympy_extras.concrete.expr_with_limits import Product
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Product):
        if not isinstance(node, Product) or not node.has(n):
            continue
        closed = attempt(lambda: node.doit(), settings.timeout, native=True)
        if closed is not None and not closed.has(Product):
            rules[node] = closed
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _infinite_product(node: Basic, n: Symbol) -> Optional[Expr]:
    """``Product(f(k), (k, a, oo))`` for ``Product(f(k), (k, a, u(n)))``
    with ``u`` tending to infinity, ``f`` free of ``n``, positive from
    ``a`` on, and ``f(k) - 1`` of one sign with a convergent sum: then the
    partial products tend to that infinite product, which is not 0.
    ``None`` for another node."""
    from sympy_extras.concrete.convergence import is_convergent
    from sympy_extras.concrete.expr_with_limits import Product
    if not isinstance(node, Product) or len(node.limits) != 1:
        return None
    k, lower, upper = node.limits[0]
    f = node.function
    if f.has(n) or lower.has(n) or lower.is_integer is not True or not isinstance(_limit_inf(upper, n), Infinity):
        return None
    j = Dummy('j', integer=True, nonnegative=True)
    shifted = as_expr(f.subs(k, lower + j))
    step = shifted - 1
    if shifted.is_positive is not True or (step.is_positive is not True and step.is_negative is not True):
        return None
    if attempt(lambda: is_convergent(f - 1, k, None, lower), settings.timeout, native=True) is not True:
        return None
    return Product(f, (k, lower, Infinity()))


def _products_as_factors(e: Expr, n: Symbol) -> Optional[Expr]:
    """``e`` with the convergent products of :func:`_infinite_product`
    which are factors (or bases of powers with bounded exponents) replaced
    by the infinite products (asymptotically equivalent factors); ``None``
    when a product of ``n`` stands elsewhere or does not converge."""
    from sympy_extras.concrete.expr_with_limits import Product
    if not any(node.has(n) for node in e.atoms(Product)):
        return e
    if isinstance(e, Product):
        return _infinite_product(e, n)
    if isinstance(e, Mul):
        factors: list[Expr] = []
        for a in e.args:
            if not isinstance(a, Expr):
                return None
            found = _products_as_factors(a, n)
            if found is None:
                return None
            factors.append(found)
        return mul(*factors)
    if isinstance(e, Pow) and not e.exp.has(Product):
        bound = _limit_inf(e.exp, n) if e.exp.has(n) else e.exp
        if bound is None or not bound.is_number or bound.is_finite is not True:
            return None
        base = _products_as_factors(e.base, n)
        return None if base is None else base**e.exp
    return None


def _powers_of_a_parity(e: Expr) -> Expr:
    """``e`` with the powers of negative numbers to an even or odd
    exponent written with the positive base: ``(-b)**m = (-1)**m*b**m``
    (the core keeps ``(-GoldenRatio)**(-n)`` for an odd ``n``, and the limit
    of ``fibonacci(n)**(1/n)`` met a logarithm of a negative number)."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Pow):
        if not isinstance(node, Pow) or node.base.is_negative is not True or not node.base.is_number:
            continue
        if node.exp.is_even is True:
            rules[node] = (-node.base)**node.exp
        elif node.exp.is_odd is True:
            rules[node] = -(-node.base)**node.exp
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


def _fibonacci_as_golden_ratio(e: Expr) -> Expr:
    """SymPy's ``rewrite(fibonacci, GoldenRatio)``: Binet's formula."""
    rules: dict[Basic, Basic] = {}
    for node in e.atoms(Fibonacci):
        if isinstance(node, Fibonacci) and len(node.args) == 1:
            k = as_expr(node.args[0])
            rules[node] = (GoldenRatio**k - 1/(-GoldenRatio)**k)/(2*GoldenRatio - 1)
    return as_expr(e._xreplace_evaluated(rules)) if rules else e


# PORTED FROM SYMPY: sympy/series/limitseq.py:limit_seq
@evaluating
def limit_seq(expr: Union[ExprLike, RecursiveSeq], n: Optional[Symbol] = None, trials: int = 5) -> Optional[Expr]:
    """The limit of the sequence ``expr`` as the integer ``n`` tends to
    positive infinity, ``None`` when it is not found (the algorithm is
    designed for rational functions, indefinite sums and products, and
    terms of alternating sign).

    A sequence without a limit gives the bounds of its terms,
    ``AccumBounds(a, b)``: on the classes of ``n`` modulo a period where
    an oscillating term has a simple form there (``sin(pi*sqrt(n**2 +
    1))`` tends to 0, ``frac(n/2)`` takes the values 0 and 1/2,
    ``n*sin(2*pi*E*n!)`` tends to ``2*pi``:
    :mod:`~sympy_extras.series.sequenceclasses`); the bounds of the limit
    of the function of a real variable only when its oscillations are
    dense at the integers (``sin(n**2)``, ``sin(sqrt(n))``; a symbol or a
    number whose rationality is not known counts as irrational), else
    ``None`` (``sin(2**n)``). The Lucas, Genocchi and Bernoulli numbers are
    written in exact forms, the Euler, Andre, Bell, tribonacci and partition
    numbers which are factors by asymptotic equivalents
    (:mod:`~sympy_extras.series.sequencenumbers`), and a convergent product
    up to ``n`` without a closed form which is a factor by the infinite
    product, unevaluated. See ``docs/conventions.md``.

    Not SymPy's: indefinite sums ``Sum(f(k), (k, a, n))`` with a summand
    free of ``n`` by their Euler–Maclaurin expansions with their constants
    (:func:`~sympy_extras.series.eulermaclaurin.sum_expansion`: zeta
    values, Stieltjes constants, ``Subs(Derivative(zeta(s), s), s, a)``),
    products without closed form by the expansions of their logarithms,
    and a recursive sequence ``a(n) = f(a(n - 1))``
    (:class:`~sympy_extras.series.sequences.RecursiveSeq`) by a fixed point
    of ``f`` which attracts it: proved by interval arithmetic (the terms
    enter an interval around the fixed point where ``|f'| < 1``).

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo, pi, sqrt
    >>> from sympy_extras.functions import bernoulli, cos, factorial, harmonic, log, sin
    >>> from sympy_extras.series.limitseq import limit_seq
    >>> n = Symbol('n')
    >>> limit_seq((5*n**3 + 3*n**2 + 4) / (3*n**3 + 4*n - 5), n)
    5/3
    >>> limit_seq((-1)**n/n, n), limit_seq(cos(n)/n, n)
    (0, 0)
    >>> limit_seq(n**3/2**n, n)
    0
    >>> m = Symbol('m', integer=True, positive=True)
    >>> limit_seq(sin(pi*sqrt(m**2 + 1)), m), limit_seq(bernoulli(m)/factorial(m), m)
    (0, 0)
    >>> from sympy_extras.concrete.expr_with_limits import Sum
    >>> k = Symbol('k', integer=True, positive=True)
    >>> limit_seq(Sum(log(k), (k, 1, m)) - m*log(m) + m - log(m)/2, m)
    log(2*pi)/2
    >>> from sympy_extras.core.function import Function
    >>> from sympy_extras.series.sequences import RecursiveSeq
    >>> y = Function('y')
    >>> limit_seq(RecursiveSeq(sqrt(2 + y(m - 1)), y(m), m, [0]))
    2
    """
    if isinstance(expr, RecursiveSeq):
        return _limit_of_recursive(expr)
    e = to_expr(expr)
    # not SymPy's: within the time limit of the settings (the differences of Abs(sin(n))*log(n)/n grow
    # at every trial and the limits of their quotients did not return)
    deadline: Optional[Deadline] = None
    found: Optional[Expr]
    try:
        with time_limit(settings.timeout, native=True) as deadline:
            found = _limit_seq_of(e, n, trials, 0)
    except TimeLimitExceeded as expiry:
        if not expiry.expired(deadline):
            raise
        found = None
    if found is not None and not isinstance(found, AccumBounds) and found.has(AccumBounds):
        found = _combined_bounds(found)
    # (oo times the sign of a constant which is a zero that is not seen: no limit was found)
    if found is None or isinstance(found, NaN):
        return None
    return _tidy_number(found)


def _rational_bounds(e: Expr) -> Optional[tuple[Fraction, Fraction]]:
    """Rational numbers below and above the real number ``e`` (or the
    ends of the bounds ``e``), from its reliable value widened by a margin
    far larger than its error."""
    ends = (e.min, e.max) if isinstance(e, AccumBounds) else (e, e)
    found: list[Fraction] = []
    for end, side in zip(ends, (-1, 1)):
        value = reliable_value(end, 30)
        if value is None or value.is_extended_real is not True or not isinstance(value, Float):
            return None
        middle = Fraction(str(value))
        found.append(middle + side*Fraction(1, 10**20)*(1 + abs(middle)))
    return (found[0], found[1])


def _limit_of_recursive(sequence: RecursiveSeq) -> Optional[Expr]:
    """The limit of ``a(n) = f(a(n - 1))`` (``f`` free of ``n``, one real
    initial value) when it is a fixed point ``L`` of ``f`` (a root of
    ``f(t) = t`` found by the solver and checked) with an interval ``K =
    [c - d, c + d]``, ``|c - L| < d/4``, on which the interval arithmetic of
    the core bounds ``|f'|`` by ``q < 1``: ``f`` is a contraction of ``[L -
    3*d/4, L + 3*d/4]`` into itself, and the terms, enclosed by rational
    intervals computed with the same arithmetic, enter ``[c - d/2, c +
    d/2]``, inside it. ``None`` otherwise: no such fixed point (a fixed
    point without a closed form, as that of ``cos``; a repelling one), or
    the terms do not enter the interval in 200 steps."""
    from sympy_extras.solvers.solvers import checksol, solve_equation
    if sequence.degree != 1 or len(sequence.initial.args) != 1:
        return None
    y, n = sequence.y, sequence.n
    t = Dummy('t', real=True)
    rhs = as_expr(sequence.recurrence.rhs)
    f = as_expr(rhs.subs(y(n - 1), t))
    if f.has(n) or f.atoms(AppliedUndef) or f.free_symbols - {t}:
        return None
    first = sequence.initial.args[0]
    if not isinstance(first, Expr) or first.free_symbols:
        return None
    if checksol(f - t, t, first) is True:
        # a fixed point from the start
        return first
    start = _rational_bounds(first)
    if start is None:
        return None
    candidates = attempt(lambda: solve_equation(f - t, t, cases=False), settings.timeout, native=True)
    if not candidates:
        return None
    derivative = f.diff(t)
    # the attracting fixed points with their intervals (centre, half width)
    attracting: list[tuple[Expr, Fraction, Fraction]] = []
    for fixed in candidates:
        if fixed.free_symbols or fixed.has(AccumBounds) or checksol(f - t, t, fixed) is not True:
            continue
        at_fixed = _rational_bounds(fixed)
        slope = _rational_bounds(abs_(derivative.subs(t, fixed)))
        if at_fixed is None or slope is None or not slope[1] < 1:
            continue
        c = (at_fixed[0] + at_fixed[1])/2
        for j in range(1, 40):
            d = Fraction(1, 2**j)
            interval = AccumBounds(number_from_fraction(c - d), number_from_fraction(c + d))
            bounds = attempt(lambda: derivative.subs(t, interval), settings.timeout, native=True)
            if bounds is None:
                continue
            enclosure = _rational_bounds(bounds)
            if enclosure is not None and -1 < enclosure[0] and enclosure[1] < 1:
                attracting.append((fixed, c, d))
                break
    if not attracting:
        return None
    # the terms, in rational intervals
    low, high = start
    for _ in range(200):
        for fixed, c, d in attracting:
            if c - d/2 <= low and high <= c + d/2:
                return fixed
        point = AccumBounds(number_from_fraction(low), number_from_fraction(high))
        image = attempt(lambda: f.subs(t, point), settings.timeout, native=True)
        if image is None:
            return None
        step = _rational_bounds(image)
        if step is None or step[1] - step[0] > 10**6:
            return None
        low, high = step
    return None


def _tidy_number(found: Expr) -> Expr:
    """A limit which is a number with ``GoldenRatio``, the imaginary unit
    or a gamma function in its shortest form among itself and its
    simplifications (with ``GoldenRatio`` written as ``(1 + sqrt(5))/2``):
    ``sqrt(5)/(2*GoldenRatio - 1)`` is 1, ``1/(gamma(1 - I)*gamma(1 + I))``
    is ``sinh(pi)/pi``, ``8/((sqrt(3) - 3*I)*(sqrt(3) + 3*I))`` is 2/3."""
    from sympy_extras.core.function import count_ops
    from sympy_extras.core.numbers import I
    from sympy_extras.core.power import sqrt
    from sympy_extras.simplify.simplify import simplify
    if isinstance(found, AccumBounds) or found.free_symbols or not found.has(GoldenRatio, I, Gamma):
        return found
    candidates: list[Expr] = [found]
    for form in (found, as_expr(found.subs(GoldenRatio, (1 + sqrt(5))/2))):
        simpler = attempt(lambda: simplify(form), 2.0, native=True)
        if simpler is not None and not simpler.free_symbols:
            candidates.append(simpler)

    def size(c: Expr) -> tuple[int, int]:
        operations = count_ops(c)
        return (operations.p if isinstance(operations, Integer) else 0, len(str(c)))

    return min(candidates, key=size)


def _combined_bounds(e: Expr) -> Expr:
    """A sum of numbers and of numbers times bounds as bounds: ``cos(1/2)*
    AccumBounds(-sqrt(3)*pi, sqrt(3)*pi/3) - 2*sin(1/2)*Si(1/2)`` stays a
    sum when the sign of the factor is not known to the core; it is read
    from its numerical value. ``e`` itself for another expression."""
    low: list[Expr] = []
    high: list[Expr] = []
    for term in Add.make_args(e):
        if not term.has(AccumBounds):
            if not _is_real_number(term):
                return e
            low.append(term)
            high.append(term)
            continue
        factors = Mul.make_args(term)
        bounds = [factor for factor in factors if isinstance(factor, AccumBounds)]
        coefficient = mul(*[factor for factor in factors if not isinstance(factor, AccumBounds)])
        if len(bounds) != 1 or coefficient.has(AccumBounds) or not _is_real_number(coefficient):
            return e
        value = reliable_value(coefficient, 30)
        if value is None or value.is_extended_real is not True or value.is_zero is not False:
            return e
        ends = (coefficient*bounds[0].min, coefficient*bounds[0].max)
        if value.is_negative is True:
            ends = (ends[1], ends[0])
        low.append(ends[0])
        high.append(ends[1])
    return accum_bounds(add(*low), add(*high))


def _limit_seq_of(e: Expr, n: Optional[Symbol], trials: int, depth: int) -> Optional[Expr]:
    """:func:`limit_seq` at a depth of the mutual recursion with
    :func:`dominant`.

    The comparison of two terms with sums is the limit of a quotient with
    the same sums, whose differences have them again: SymPy's functions
    call each other without end on ``Sum(a)/(Sum(b)*Sum(c))`` with
    growing expressions (sympy/sympy#31275, V214). Beyond ``_MAX_DEPTH``
    the limit is not found.
    """
    if depth > _MAX_DEPTH:
        return None
    if n is None:
        free = [s for s in e.free_symbols if isinstance(s, Symbol)]
        if len(free) == 1:
            n = free[0]
        elif not free:
            return e
        else:
            raise ValueError("Expression has more than one variable. Please specify a variable.")
    elif n not in e.free_symbols:
        return e

    e = _fibonacci_as_golden_ratio(e)
    # not SymPy's: the Lucas, Genocchi and Bernoulli numbers in exact forms, and the Euler, Bell, ... numbers
    # which are factors by asymptotic equivalents (sequencenumbers)
    from sympy_extras.series.sequencenumbers import exact_number_forms, number_equivalents
    e = exact_number_forms(e, n)
    equivalent = number_equivalents(e, n)
    if equivalent is not None:
        e = equivalent
    e = _products_evaluated(e, n)
    as_factors = _products_as_factors(e, n)
    if as_factors is not None:
        e = as_factors
    from sympy_extras.concrete.expr_with_limits import Product
    if any(node.has(n) for node in e.atoms(Product)):
        # not SymPy's: products without a closed form by the expansions of their logarithms
        by_expansions = _limit_by_product_expansions(e, n)
        if by_expansions is not None:
            return by_expansions
    e = as_expr(e.rewrite(Factorial, Subfactorial, RisingFactorial, FallingFactorial, Gamma))
    from math import lcm
    of_roots = _classes_of_the_roots(e, n) if _has_sum(e) else 1
    # not SymPy's: sin, cos, tan, ... of pi*n*p/q + c take finitely many values over the integers, one for
    # each class of n modulo the period (cot(pi*n - pi/3) is the constant -sqrt(3)/3, and the limit of the
    # function of a real variable, AccumBounds(-oo, oo), was returned; the even and the odd terms alone do
    # not separate the values of sin(pi*n/2))
    waves = _periodic_waves(e, n)
    # not SymPy's: and the nodes with a form on each class of n (sequenceclasses): sin(pi*sqrt(n**2 + 1)) is
    # (-1)**n*sin(pi*(sqrt(n**2 + 1) - n)), frac(n/2) takes the values 0 and 1/2, sin(2*pi*E*n!) is
    # sin(2*pi*(1/(n + 1) + ...)), bernoulli(n) is 0 at the odd n
    from sympy_extras.series.sequenceclasses import class_forms
    forms = class_forms(e, n, {wave.node for wave in waves})
    classes = lcm(of_roots, *[wave.period for wave in waves], *[form.period for form in forms])
    if classes > _MAX_CLASSES:
        waves = []
        forms = []
        classes = of_roots
    if classes > 1 or waves or forms:
        # a pole of the summand at k = n/2 - 1/3: the position of the points with respect to it depends on
        # the class of n modulo 2, and each class has its limit
        index = Dummy('n', integer=True, positive=True)
        errors = {error for form in forms for error in form.errors}
        values: list[Expr] = []
        for j in range(classes):
            rules: dict[Basic, Basic] = {wave.node: wave.at(j) for wave in waves}
            rules.update({form.node: form.at(j) for form in forms})
            of_class = as_expr(e._xreplace_evaluated(rules)) if rules else e
            if any(isinstance(node, (NaN, ComplexInfinity)) for node in rules.values()):
                # a pole of a wave at every term of the class: the sequence is not defined
                return None
            value = _limit_seq_of(as_expr(of_class._xreplace_evaluated({n: classes*index + j})), index, trials,
                                  depth + (1 if of_roots > 1 else 0))
            if value is None or isinstance(value, Limit) or any(value.has(error) for error in errors):
                # (a limit which depends on the error term of a form is not found)
                return None
            values.append(value)
        return _bounds_of_the_classes(values)
    n_ = Dummy("n", integer=True, positive=True)
    n1 = Dummy("n", odd=True, positive=True)
    n2 = Dummy("n", even=True, positive=True)

    # a negative number raised to a power in n, or a trigonometric
    # function: the even and the odd terms separately
    powers = [(p.base, p.exp) for p in e.atoms(Pow) if isinstance(p, Pow)]
    first: Optional[Expr]
    if any(b.is_negative is True and x.has(n) for b, x in powers) or e.has(Cos, Sin):
        first = _limit_seq(_powers_of_a_parity(as_expr(e._xreplace_evaluated({n: n1}))), n1, trials, depth)
        if first is not None:
            second = _limit_seq(_powers_of_a_parity(as_expr(e._xreplace_evaluated({n: n2}))), n2, trials, depth)
            if second is None or not _same_value(first, second):
                if second is not None and first.is_comparable and second.is_comparable:
                    return accum_bounds(min_(first, second), max_(first, second))
                return None
            if first != second:
                from sympy_extras.simplify.simplify import simplify
                first = simplify(first)
    else:
        first = _limit_seq(as_expr(e._xreplace_evaluated({n: n_})), n_, trials, depth)
    if first is not None:
        return first
    if isinstance(e, Add):
        limits = [_limit_seq_of(term, n, trials, depth) for term in e.args if isinstance(term, Expr)]
        found: list[Expr] = []
        for result in limits:
            if result is None:
                return None
            found.append(result)
        return add(*found)
    # the absolute value may be easier (not with a sum): when it tends to
    # 0, so does the sequence
    if not _has_sum(e):
        lim = _limit_seq(abs_(as_expr(e._xreplace_evaluated({n: n_}))), n_, trials, depth)
        if lim is not None and lim.is_zero is True:
            return Integer(0)
    return None
