"""Summation round, task SC: Euler sums and series of zeta values in
``Sum.doit`` (:func:`~sympy_extras.concrete.eulersums.harmonic_series`,
:func:`~sympy_extras.concrete.zetasums.zeta_value_series`), each value
checked to 30 digits against mpmath: the series with the weight 1 by the
Euler-Maclaurin formula from the 60th term (the harmonic numbers through
the digamma and Hurwitz zeta functions), the others by ``nsum``."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras.concrete import eulersums
from sympy_extras.concrete.eulersums import (alternating_euler_sum, euler_series_method, euler_sum, harmonic_series,
                                             quadratic_euler_sum, zeta_ones)
from sympy_extras.concrete.expr_with_limits import Sum, sum_
from sympy_extras.concrete.summations import summation
from sympy_extras.concrete.zetasums import zeta_value_series
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import E, EulerGamma, I, Integer, Rational, oo, pi
from sympy_extras.core.relational import eq, lt
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import Ei, abs_, factorial, harmonic, log, polygamma, polylog, zeta
from sympy_extras.core.logic import true
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise

k = Symbol('k', integer=True)
x = Symbol('x')
a = Symbol('a')
y = Symbol('y', positive=True)
two = Integer(2)

Term = Callable[[mpmath.mpf], mpmath.mpf]

#: the working precision of the numerical sums
_DIGITS = 50


def _h(n: mpmath.mpf, p: int = 1) -> mpmath.mpf:
    """The harmonic number of order ``p`` at a real ``n``."""
    if p == 1:
        return mpmath.psi(0, n + 1) + mpmath.euler
    return mpmath.zeta(p) - mpmath.zeta(p, n + 1)


def _euler_maclaurin(f: Term, start: int, terms: int = 60, order: int = 8) -> mpmath.mpf:
    """``sum(f(n), n >= start)``: the first terms added, the tail by the
    Euler-Maclaurin formula (an integral and the derivatives at the 60th
    term, where they are small)."""
    with mpmath.workdps(_DIGITS):
        head = mpmath.fsum(f(mpmath.mpf(n)) for n in range(start, terms))
        tail = mpmath.quad(f, [terms, 2*terms, 4*terms, mpmath.inf]) + f(mpmath.mpf(terms))/2
        derivatives = list(mpmath.diffs(f, terms, 2*order))
        for j in range(1, order + 1):
            tail -= mpmath.bernoulli(2*j)/mpmath.factorial(2*j)*derivatives[2*j - 1]
        return head + tail


def _nsum(f: Term, start: int) -> mpmath.mpf:
    with mpmath.workdps(_DIGITS):
        return mpmath.nsum(f, [start, mpmath.inf])


def _close(value: Optional[Expr], number: mpmath.mpf) -> bool:
    """``value`` agrees with ``number`` to 30 digits."""
    assert value is not None
    digits = str(value.evalf(45))
    with mpmath.workdps(_DIGITS):
        return bool(abs(mpmath.mpf(digits) - number) < mpmath.mpf(10)**-30*max(1, abs(number)))


def _same(u: Optional[Expr], v: Expr) -> bool:
    return u is not None and (u - v).expand() == 0


def test_the_task_list() -> None:
    # the sums of the task, through Sum.doit: unevaluated before this round
    assert _same(sum_(harmonic(k)/k**2, (k, 1, oo)).doit(), 2*zeta(Integer(3)))
    assert _same(summation((-1)**(k + 1)*harmonic(k)/k, (k, 1, oo)), pi**2/12 - log(two)**2/2)
    assert _same(summation(harmonic(k)/(k*(k + 1)), (k, 1, oo)), pi**2/6)
    assert _same(summation(harmonic(k, 2)/k**2, (k, 1, oo)), 7*pi**4/360)
    assert _same(summation(harmonic(k)**2/k**2, (k, 1, oo)), 17*pi**4/360)
    assert summation(harmonic(k)*x**k, (k, 1, oo)) == \
        piecewise((-log(1 - x)/(1 - x), lt(abs_(x), 1)), (sum_(x**k*harmonic(k), (k, 1, oo)), true))
    # sum(H_k/k!) = e*sum((-1)**(j + 1)/(j*j!)) = e*(gamma + E_1(1))
    assert _same(summation(harmonic(k)/factorial(k), (k, 1, oo)), E*(EulerGamma - Ei(-Integer(1))))
    assert summation(zeta(k) - 1, (k, 2, oo)) == 1
    assert summation(zeta(2*k) - 1, (k, 1, oo)) == Rational(3, 4)
    assert summation((-1)**k*(zeta(k) - 1), (k, 2, oo)) == Rational(1, 2)


def test_linear_euler_sums_by_euler_formula() -> None:
    # weight s + 1 for every s >= 2 (Euler), against the series
    for s in range(2, 9):
        value = summation(harmonic(k)/k**s, (k, 1, oo))
        assert _same(value, euler_sum(1, s) or Integer(0)), s
    for s in (3, 8):
        value = summation(harmonic(k)/k**s, (k, 1, oo))
        assert _close(value, _euler_maclaurin(lambda n: _h(n)/n**s, 1)), s


def test_task_values_numerically() -> None:
    cases: list[tuple[Expr, int, Term]] = [
        (harmonic(k)/k**2, 1, lambda n: _h(n)/n**2),
        (harmonic(k)/(k*(k + 1)), 1, lambda n: _h(n)/(n*(n + 1))),
        (harmonic(k, 2)/k**2, 1, lambda n: _h(n, 2)/n**2),
        (harmonic(k)**2/k**2, 1, lambda n: _h(n)**2/n**2),
    ]
    for term, start, f in cases:
        assert _close(summation(term, (k, start, oo)), _euler_maclaurin(f, start)), term
    assert _close(summation((-1)**(k + 1)*harmonic(k)/k, (k, 1, oo)),
                  _nsum(lambda n: (-1)**(int(n) + 1)*_h(n)/n, 1))
    assert _close(summation(harmonic(k)/factorial(k), (k, 1, oo)),
                  _nsum(lambda n: _h(n)/mpmath.factorial(n), 1))
    value = summation(harmonic(k)*x**k, (k, 1, oo))
    assert isinstance(value, Piecewise)
    for point in (Rational(1, 3), Rational(-9, 10)):
        assert _close(value.args[0].expr.subs(x, point),
                      _nsum(lambda n: _h(n)*mpmath.mpf(point.p)**n/mpmath.mpf(point.q)**n, 1))
    for term, start, number in [(zeta(k) - 1, 2, 1), (zeta(2*k) - 1, 1, 0.75), ((-1)**k*(zeta(k) - 1), 2, 0.5)]:
        assert _close(summation(term, (k, start, oo)), mpmath.mpf(number))
    assert mpmath.almosteq(_nsum(lambda n: mpmath.zeta(n) - 1, 2), 1, 10**-30)
    assert mpmath.almosteq(_nsum(lambda n: mpmath.zeta(2*n) - 1, 1), 0.75, 10**-30)
    assert mpmath.almosteq(_nsum(lambda n: (-1)**int(n)*(mpmath.zeta(n) - 1), 2), 0.5, 10**-30)


def test_rational_weights_shifts_and_polygamma() -> None:
    cases: list[tuple[Expr, int, Term]] = [
        (harmonic(k)/(k*(k + 1)*(k + 2)), 1, lambda n: _h(n)/(n*(n + 1)*(n + 2))),
        (harmonic(k)/k - harmonic(k)/(k + 1), 1, lambda n: _h(n)/(n*(n + 1))),
        (harmonic(k)/(k + 1)**2, 0, lambda n: _h(n)/(n + 1)**2),
        (harmonic(k - 1)/k**3, 1, lambda n: _h(n - 1)/n**3),
        (harmonic(k + 2, 3)*(2*k - 1)/(k**2*(k + 1)**3), 1, lambda n: _h(n + 2, 3)*(2*n - 1)/(n**2*(n + 1)**3)),
        (harmonic(k, 2)/(k*(k + 1)), 1, lambda n: _h(n, 2)/(n*(n + 1))),
        (polygamma(1, k + 1)/k, 1, lambda n: mpmath.psi(1, n + 1)/n),
        (polygamma(0, k + 2)/(k**2*(k + 3)), 1, lambda n: mpmath.psi(0, n + 2)/(n**2*(n + 3))),
        (polygamma(2, k), 1, lambda n: mpmath.psi(2, n)),
        (polygamma(3, k + 1)*k, 1, lambda n: mpmath.psi(3, n + 1)*n),
        (harmonic(k)**2/((k + 1)*(k + 2)), 0, lambda n: _h(n)**2/((n + 1)*(n + 2))),
        (harmonic(k)**2/k**3, 1, lambda n: _h(n)**2/n**3),
        (harmonic(k + 1)**2/(k + 2)**2 - harmonic(k)/k**4, 1, lambda n: _h(n + 1)**2/(n + 2)**2 - _h(n)/n**4),
        (harmonic(k)*polygamma(0, k + 1)/k**2, 1, lambda n: _h(n)*mpmath.psi(0, n + 1)/n**2),
        (harmonic(k)/k**2 + 1/(k**2 + 1), 1, lambda n: _h(n)/n**2 + 1/(n**2 + 1)),
    ]
    for term, start, f in cases:
        value = summation(term, (k, start, oo))
        assert not value.has(Sum), term
        assert _close(value, _euler_maclaurin(f, start)), term
    assert _same(summation(polygamma(1, k + 1)/k, (k, 1, oo)), zeta(Integer(3)))
    assert _same(summation(polygamma(2, k), (k, 1, oo)), -pi**2/3)
    # (the tail zeta(3) - harmonic(k, 3) summed with a constant weight, by exchanging the sums)
    assert _same(summation(zeta(Integer(3)) - harmonic(k, 3), (k, 1, oo)), pi**2/6 - zeta(Integer(3)))
    assert _close(summation(k*(zeta(Integer(4)) - harmonic(k, 4)), (k, 1, oo)),
                  _nsum(lambda n: n*mpmath.zeta(4, n + 1), 1))
    assert _same(summation(a*harmonic(k)/k**2, (k, 1, oo)), 2*a*zeta(Integer(3)))


def test_alternating_sums() -> None:
    cases: list[tuple[Expr, int, Term]] = [
        ((-1)**k*harmonic(k)/k**2, 1, lambda n: (-1)**int(n)*_h(n)/n**2),
        ((-1)**k*harmonic(k)/k**3, 1, lambda n: (-1)**int(n)*_h(n)/n**3),
        ((-1)**k*harmonic(k)/k**6, 1, lambda n: (-1)**int(n)*_h(n)/n**6),
        ((-1)**k*harmonic(k)/(k + 1), 1, lambda n: (-1)**int(n)*_h(n)/(n + 1)),
        ((-1)**k*harmonic(k, 2)/(k*(k + 1)), 1, lambda n: (-1)**int(n)*_h(n, 2)/(n*(n + 1))),
        ((-1)**k*polygamma(0, k)/k, 1, lambda n: (-1)**int(n)*mpmath.psi(0, n)/n),
        ((-1)**k*harmonic(k + 1)/(k + 2)**2, 0, lambda n: (-1)**int(n)*_h(n + 1)/(n + 2)**2),
    ]
    for term, start, f in cases:
        value = summation(term, (k, start, oo))
        assert not value.has(Sum), term
        assert _close(value, _nsum(f, start)), term
    # A(2, 2) and A(1, 5) are not in the table
    assert summation((-1)**k*harmonic(k, 2)/k**2, (k, 1, oo)).has(Sum)


def test_generating_functions() -> None:
    half, third = Rational(1, 2), Rational(-1, 3)
    cases: list[tuple[Expr, int, Term]] = [
        (harmonic(k)/2**k, 1, lambda n: _h(n)/2**n),
        (harmonic(k, 3)*third**k, 1, lambda n: _h(n, 3)*(-mpmath.mpf(1)/3)**n),
        (k*harmonic(k)**2*half**k, 1, lambda n: n*_h(n)**2/2**n),
        (harmonic(k)*third**k/k, 1, lambda n: _h(n)*(-mpmath.mpf(1)/3)**n/n),
        (harmonic(k)*half**k/(k + 2), 2, lambda n: _h(n)/(2**n*(n + 2))),
        (k**2*harmonic(k)*3**k/factorial(k), 1, lambda n: n**2*_h(n)*3**n/mpmath.factorial(n)),
        ((-1)**k*harmonic(k)/factorial(k), 1, lambda n: (-1)**int(n)*_h(n)/mpmath.factorial(n)),
        (polygamma(0, k + 2)*(-2)**k*(1 - k)/factorial(k), 2,
         lambda n: mpmath.psi(0, n + 2)*(-2)**int(n)*(1 - n)/mpmath.factorial(n)),
    ]
    for term, start, f in cases:
        value = summation(term, (k, start, oo))
        assert not value.has(Sum) and not value.has(I), term
        assert _close(value, _nsum(f, start)), term
    assert _same(summation(harmonic(k)/2**k, (k, 1, oo)), 2*log(two))
    # with a parameter: the condition of convergence, and the case w = 0 of log(w)
    value = summation(harmonic(k)*x**k/(k + 1), (k, 1, oo))
    assert isinstance(value, Piecewise) and value.args[0].cond == eq(x, 0) and value.args[0].expr == 0
    value = summation(harmonic(k)*x**k/factorial(k), (k, 1, oo))
    assert isinstance(value, Piecewise) and value.args[0].expr == 0 and value.args[0].cond == eq(x, 0)
    generic = value.args[1].expr
    for p, q in [(7, 10), (-13, 10)]:
        assert _close(generic.subs(x, Rational(p, q)), _nsum(lambda n: _h(n)*(mpmath.mpf(p)/q)**n/mpmath.factorial(n), 1))
    assert _same(summation(harmonic(k)*y**k/factorial(k), (k, 1, oo)), E**y*(EulerGamma + log(y) - Ei(-y)))
    value = summation(harmonic(k)*y**k, (k, 1, oo))
    assert isinstance(value, Piecewise) and _same(value.args[0].expr, -log(1 - y)/(1 - y))


def test_base_values() -> None:
    z3, z5 = zeta(Integer(3)), zeta(Integer(5))
    # Drinfeld's formula against Euler's zeta(2, 1) = zeta(3), zeta(3, 1) = zeta(4)/4 and the duality
    # zeta(3, 1, 1) = zeta(4, 1)
    assert zeta_ones(2, 1) == z3 and zeta_ones(3, 1) == pi**4/360 and zeta_ones(2, 2) == pi**4/90
    assert zeta_ones(3, 2) == zeta_ones(4, 1) == (2*z5 - pi**2*z3/6).expand()
    assert zeta_ones(2, 4) == zeta(Integer(6)) and zeta_ones(3, 3) == zeta_ones(5, 1)
    assert _close(zeta_ones(5, 1), _euler_maclaurin(lambda n: _h(n - 1)/n**5, 1))
    for q in (2, 3, 4, 5, 7):
        value = quadratic_euler_sum(q)
        assert _close(value, _euler_maclaurin(lambda n: _h(n)**2/n**q, 1)), q
    assert quadratic_euler_sum(6) is None and quadratic_euler_sum(1) is None
    for p, q in [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (2, 1)]:
        value = alternating_euler_sum(p, q)
        assert _close(value, _nsum(lambda n: (-1)**(int(n) + 1)*_h(n, p)/n**q, 1)), (p, q)
    assert alternating_euler_sum(2, 2) is None and alternating_euler_sum(1, 5) is None


def test_left_alone() -> None:
    # divergent series, unknown values, undefined terms, parameters in the zeta series
    for term, start in [(harmonic(k)/k, 1), (harmonic(k)*2**k, 1), (harmonic(k, 2)/k**6, 1),
                        (harmonic(k)/(k + a)**2, 1), (harmonic(k)/k**a, 1), (harmonic(k)/k**2, 0),
                        (polygamma(0, k)/k**2, 0), (harmonic(k)*(-1)**k, 1), (harmonic(k, 3)/(k + 3), 0),
                        (harmonic(k)*harmonic(k, 2)/k**3, 1), (polygamma(1, k) - 1/k, 1), (x**k*zeta(k), 2),
                        (zeta(k) - 1, 1), (zeta(k)/k - 1/k, 2), (harmonic(k)*I**k, 1)]:
        assert summation(term, (k, start, oo)).has(Sum), term
    assert harmonic_series(harmonic(k)/k**2, k, -1) is None
    assert euler_series_method(harmonic(k)/k**2, k, Integer(1), Integer(10)) is None
    assert euler_series_method(1/k**2, k, Integer(1), oo) is None
    assert zeta_value_series(zeta(k)*x**k, k, 2) is None


def test_zeta_series() -> None:
    assert zeta_value_series(zeta(2*k)/4**k, k, 1) == Rational(1, 2)
    assert _same(zeta_value_series(k*(zeta(k + 1) - 1), k, 1), pi**2/6)
    assert _same(summation(zeta(k)/2**k, (k, 2, oo)), log(two))
    assert _close(summation(zeta(2*k + 1) - 1, (k, 1, oo)),
                  _nsum(lambda n: mpmath.zeta(2*n + 1) - 1, 1))
    assert _close(summation((zeta(2*k) - 1)/2**k, (k, 1, oo)), _nsum(lambda n: (mpmath.zeta(2*n) - 1)/2**n, 1))
    assert _close(summation(k*(-1)**k*(zeta(2*k) - 1), (k, 1, oo)),
                  _nsum(lambda n: n*(-1)**int(n)*(mpmath.zeta(2*n) - 1), 1))


def test_polygamma_series_unchanged() -> None:
    # polygamma_series keeps its forms (the integrals by series use it)
    n = Symbol('n')
    assert eulersums.polygamma_series(harmonic(n)**2/n**2, n) is None
    assert eulersums.polygamma_series(polylog(2, n), n) is None
