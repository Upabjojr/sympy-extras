"""Regression tests of the known bugs of batch 29, left by the summation
round: the values of a sum over a reversed range with an undefined term,
the redundant cases of the q-Chu-Vandermonde sum, the finite sums of
tribonacci numbers and of Fibonacci and tribonacci polynomials, which the
checks below the range vetoed, and the time of the sums of the test of
terms with cases of their own. Every closed form is compared with the
terms added up one by one (Karr's convention below the range), exactly."""
from __future__ import annotations

from typing import Callable, Optional

import pytest

from sympy_extras.concrete import summations as summations_module
from sympy_extras.concrete._sum_checks import term_at, value_at, without_redundant_cases
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.qhyper import QPochhammer, qpochhammer
from sympy_extras.concrete.summations import summation
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.functions import binomial, fibonacci, tribonacci
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify import hyperexpand as hyperexpand_module

k = Symbol('k', integer=True)
n = Symbol('n', integer=True)
x, b, c, q = Symbol('x'), Symbol('b'), Symbol('c'), Symbol('q')


def _karr(f: Expr, low: int, high: int, point: dict[Basic, Basic]) -> Optional[Expr]:
    """The sum of ``f`` from ``low`` to ``high`` term by term (Karr's
    convention below the range), the index substituted first; ``None``
    where a term is undefined."""
    terms = [value_at(term_at(f, k, Integer(j)), point)
             for j in (range(low, high + 1) if high >= low - 1 else range(high + 1, low))]
    total = add(*terms) if high >= low - 1 else -add(*terms)
    return None if total.has(NaN, ComplexInfinity) else total


def _closed(total: Expr, point: dict[Basic, Basic]) -> Optional[Expr]:
    """``total`` at ``point``, the symbols substituted one by one; ``None``
    where it is no number (undefined, or the sum left)."""
    found = total
    for s, v in point.items():
        found = value_at(found, {s: v})
    found = as_expr(found.doit()) if found.has(Sum) else found
    return None if found.has(NaN, ComplexInfinity, Sum) else found


def _agrees(f: Expr, low: int, total: Expr, values: range, others: dict[Basic, Basic]) -> None:
    """``total``, the sum of ``f`` from ``low`` to ``n``, is the sum of the
    terms at each ``n`` of ``values`` where they are defined, and no number
    where one of them is not."""
    for v in values:
        point: dict[Basic, Basic] = {**others, n: Integer(v)}
        direct = _karr(f, low, v, point)
        for order in (point, dict(reversed(list(point.items())))):
            closed = _closed(total, order)
            if direct is None:
                assert closed is None, (f, v, others, total)
            else:
                assert closed is not None and cancel(closed - direct) == 0, (f, v, others, total)


def test_reversed_range_with_an_undefined_term() -> None:
    # the bug: Piecewise((0, Eq(n, -1)), (1/(n + 1), True)), -1 at n = -2, where the sum is minus the term at k = -1,
    # 0/0 (the closed form was extended to every n < -1 without a look at the terms of the reversed range)
    total = Sum((-1)**k*binomial(n, k)/(k + 1), (k, 0, n)).doit()
    assert _closed(total, {n: Integer(-2)}) is None and _closed(total, {n: Integer(-5)}) is None
    _agrees((-1)**k*binomial(n, k)/(k + 1), 0, total, range(-8, 9), {})
    # the other sums of the same code: Gosper's, the telescoped rational ones (all were numbers there)
    for f, low in ((1/((k + 1)*(k + 2)), 0), (1/(k*(k + 1)), 1), ((-1)**k*binomial(n, k)/(k + 3), 0),
                   ((2*k + 1)/(k**2*(k + 1)**2), 1), (2**k/(k + 1) - 2**(k + 1)/(k + 2), 0),
                   (binomial(2*k, k)/(4**k*(k + 1)), 0), (1/((k + 3)*(k + 4)), 0)):
        _agrees(f, low, Sum(f, (k, low, n)).doit(), range(-8, 9), {})
    # (the closed form is kept down to the first undefined term: 1/3 - 1/(n + 4) for n >= -3)
    total = Sum(1/((k + 3)*(k + 4)), (k, 0, n)).doit()
    assert _closed(total, {n: Integer(-3)}) == Rational(-2, 3)
    # an upper limit n - 1: 1/6 at n = -4, where the term at k = -1 is undefined; the empty sum at n = 0, where the
    # closed form divides by 0, keeps its case
    f = (-1)**k*binomial(n, k)/(k + 2)
    total = summation(f, (k, 0, n - 1))
    for v in range(-6, 6):
        point: dict[Basic, Basic] = {n: Integer(v)}
        direct, closed = _karr(f, 0, v - 1, point), _closed(total, point)
        if direct is None:
            assert closed is None, (v, total)
        else:
            assert closed is not None and cancel(closed - direct) == 0, (v, total)
    assert total.subs(n, 0) == 0
    # a symbol which is no integer has these values at isolated points, where the sum is not defined: no case
    m = Symbol('m')
    assert Sum(1/((k + 1)*(k + 2)), (k, 0, m)).doit() == 1 - 1/(m + 2)


def test_no_redundant_cases_of_q_chu_vandermonde() -> None:
    # the bug: the cases Eq(c, 0) & Eq(n, 1), Eq(c, 0) & Eq(n, 2) and the same with Eq(b, 0), whose values,
    # unsimplified (q*(1 - b)*(1 - 1/q)/(1 - q) + 1), were those of the branches after them
    N = Symbol('N', integer=True, nonnegative=True)
    term = qpochhammer(q**(-N), q, k)*qpochhammer(b, q, k)/(qpochhammer(q, q, k)*qpochhammer(c, q, k))*q**k
    value = Sum(term, (k, 0, N)).doit()
    assert isinstance(value, Piecewise) and len(value.args) == 2
    assert value.args[0].cond == Eq(b, 0) and value.args[1].expr == b**N*QPochhammer(c/b, q, N)/QPochhammer(c, q, N)
    # the value at the points of the cases which were dropped, and around them
    points: list[dict[Basic, Basic]] = [{b: Rational(3, 7), c: Integer(0)}, {b: Integer(0), c: Integer(0)},
                                        {b: Rational(3, 7), c: Rational(-5, 11)}, {b: Integer(0), c: Rational(2, 3)},
                                        {b: Integer(5), c: Integer(0)}]
    for point in points:
        for v in range(0, 4):
            at: dict[Basic, Basic] = {**point, N: Integer(v)}
            direct = add(*[value_at(term_at(term, k, Integer(j)), at) for j in range(v + 1)])
            closed = as_expr(value_at(value, at).doit())
            assert cancel(closed - direct) == 0, (point, v, closed, direct)


def test_redundant_cases_only_where_shown() -> None:
    # a case is dropped where the branches after it are shown to have its value, and are defined there
    assert without_redundant_cases(piecewise((b*(1 - c) + c*b, Eq(n, 1)), (b**n, True))) == b**n
    kept = piecewise((Integer(1), Eq(b, -1)), (1/(b + 1) + b/(b + 1), True))
    assert without_redundant_cases(kept) == kept
    other = piecewise((Integer(2), Eq(b, 0)), (b + 1, True))
    assert without_redundant_cases(other) == other
    # (x*x**(-a - 1) is 0 at x = 0 for a symbolic a, nan at x = 0 for every number a > -1)
    a = Symbol('a')
    power = piecewise((Integer(0), Eq(x, 0)), (x*x**(-a - 1), True))
    assert without_redundant_cases(power) == power
    # (a later branch which is the unevaluated sum is no value)
    left = piecewise((Integer(0), Eq(n, 0)), (Sum(k, (k, 1, n)), True))
    assert without_redundant_cases(left) == left


def test_sums_of_tribonacci_numbers_and_fibonacci_polynomials() -> None:
    # the bug: these sums stayed unevaluated through summation: the checks of eval_sum evaluated the summand below
    # the range, where tribonacci(-1) and fibonacci(0, x) raise ValueError, so cfinite_sum_method refused them
    assert term_at(tribonacci(k), k, Integer(-1)).has(NaN)
    for f, low in ((tribonacci(k), 0), (fibonacci(k, x), 1), (tribonacci(k, x), 0), (k*tribonacci(k), 0),
                   (fibonacci(k, x)**2, 1), (tribonacci(k), 3), (2**k*tribonacci(k), 0)):
        total = summation(f, (k, low, n))
        general = total.args[-1].expr if isinstance(total, Piecewise) else total
        assert not general.has(Sum), (f, total)
        for xv in (Integer(0), Integer(-1), Rational(2, 3), 1 + I, Integer(-3)):
            _agrees(f, low, total, range(low - 3, 11), {x: xv})
    # a range with an undefined term (fibonacci(0, x), tribonacci(-1)) has no sum
    assert summation(fibonacci(k, x), (k, 0, n)).has(Sum)
    assert summation(tribonacci(k), (k, -1, n)).has(Sum)


Series = Callable[[Expr, Symbol, Expr, Expr], object]


def test_no_reversed_series_where_it_cannot_be_taken(monkeypatch: object) -> None:
    # the bug: test_a_sum_of_terms_with_cases_of_their_own took about 500 s; the sums of z**k*p(k)*binomial(n, k)
    # summed the series of the reversed terms f(a + b - k) every time the series from a had a condition, though the
    # reversed ones are only taken beside it when they hold for all the parameters, which their conditions without
    # series (a zero of the terms in the range, a pole of their ratio) already ruled out. And hyperexpand compared
    # two expansions of a hyper which were the same expression at eight points
    assert isinstance(monkeypatch, pytest.MonkeyPatch)
    z = Symbol('z')
    summed: list[Expr] = []
    compared: list[tuple[Expr, Expr]] = []
    series: Series = summations_module._difference_of_series
    same = hyperexpand_module._same_values

    def recorded(f: Expr, i: Symbol, a: Expr, b: Expr) -> object:
        summed.append(f)
        return series(f, i, a, b)

    def compared_values(u: Expr, v: Expr) -> bool:
        compared.append((u, v))
        return same(u, v)
    monkeypatch.setattr(summations_module, '_difference_of_series', recorded)
    monkeypatch.setattr(hyperexpand_module, '_same_values', compared_values)
    for f, low in ((z**k*(k + 1)*binomial(n, k), 2), (z**k*(k**2 - k)*binomial(n, k), 0)):
        total = Sum(f, (k, low, n)).doit()
        point: dict[Basic, Basic] = {n: Integer(5), z: Rational(1, 3)}
        assert _closed(total, point) == _karr(f, low, 5, point)
        # (the reversed terms of the parts z**k*k**j*binomial(n, k), z**(low + n - k)*...: a power of z with n)
        reversed_terms = [g for g in summed if any(isinstance(p, Pow) and p.base == z and p.exp.has(n)
                                                   for p in g.atoms(Pow))]
        assert summed and not reversed_terms, (f, reversed_terms)
        assert all(u != v for u, v in compared), compared
        summed.clear()
        compared.clear()
    # (the reversed terms are still summed where they are taken: Vandermonde's sum for every m)
    m = Symbol('m', integer=True, nonnegative=True)
    N = Symbol('N', integer=True, nonnegative=True)
    assert Sum(binomial(N, k)*binomial(m, N - k), (k, 0, N)).doit() in (binomial(m + N, N), binomial(m + N, m))
