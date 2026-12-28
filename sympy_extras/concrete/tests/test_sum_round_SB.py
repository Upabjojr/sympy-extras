"""Summation round, task SB: sums with harmonic numbers and nested sums in
difference fields reach ``Sum.doit`` (Karr's algorithm as a method of
:mod:`sympy_extras.concrete._sum_methods`), with new sums of fewer nested
sums where no closed form exists, harmonic numbers of a symbolic order and
hypergeometric terms times harmonic numbers.

Every closed form is compared with the sum computed term by term at the
upper limits ``n = 0, ..., 12`` (exactly, or numerically for an order which
is no integer)."""
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_value
from sympy_extras.core import Expr, Integer, Rational, Symbol, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import as_expr
from sympy_extras.core.numbers import nan, oo, zoo
from sympy_extras.functions import binomial, factorial, harmonic, sin, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.polys.polytools import cancel
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.karr import difference_field_sum, karr_sum
from sympy_extras.concrete.pisigma import rational_pisigma_field
from sympy_extras.concrete._sum_methods import methods

k, n, r = Symbol('k'), Symbol('n'), Symbol('r')
j = Symbol('j', integer=True)
ZERO = Integer(0)


def _agrees(f: Expr, lower: int, value: Expr, at: Optional[dict[Basic, Basic]] = None,
            uppers: range = range(0, 13)) -> None:
    """``value`` is the sum of ``f`` from ``lower`` to ``n`` at every ``n``
    of ``uppers`` from the empty sum on (the other symbols at ``at``):
    exactly for rational values, else to 25 digits."""
    rule: dict[Basic, Basic] = dict(at or {})
    checked = 0
    for N in uppers:
        if N < lower - 1:
            continue
        rule[n] = Integer(N)
        direct: Expr = ZERO
        for i in range(lower, N + 1):
            rule[k] = Integer(i)
            direct = direct + as_expr(f._xreplace_evaluated(rule)).doit()
        rule.pop(k, None)
        closed = as_expr(value._xreplace_evaluated(rule)).doit()
        assert not closed.has(Sum, nan, zoo), (f, N, closed)
        if isinstance(direct, Rational):
            assert closed == direct, (f, N, closed, direct)
        else:
            difference = reliable_value(closed - direct, 30)
            assert difference is not None and abs(complex(difference)) < 1e-25, (f, N, closed, direct)
        checked += 1
    assert checked >= 12


def _doit(f: Expr, lower: int) -> Expr:
    value = Sum(f, (k, lower, n)).doit()
    assert not isinstance(value, Sum), f
    return value


def _generic(value: Expr) -> Expr:
    """The last branch of a ``Piecewise`` (the value for the other ``n``)."""
    if isinstance(value, Piecewise):
        assert value.args[-1].cond == true
        return value.args[-1].expr
    return value


def test_the_method_is_registered() -> None:
    assert difference_field_sum in methods()


def test_harmonic_sums_reach_doit() -> None:
    # (these stayed unevaluated Sums: karr_sum found them, eval_sum never called it)
    for f, lower in [(harmonic(k), 1), (k*harmonic(k), 1), (harmonic(k)**2, 1), (harmonic(k, 2), 1),
                     (harmonic(k, 3), 1), (k**2*harmonic(k, 2), 1), (harmonic(k)*harmonic(k, 2), 1),
                     ((2*k + 1)*harmonic(k), 0), (harmonic(2*k), 0)]:
        _agrees(f, lower, _doit(f, lower))
    assert _generic(_doit(harmonic(k), 1)) == n*harmonic(n) - n + harmonic(n)
    # the empty sum at n = -1 is 0, where harmonic(-1) is undefined
    assert _doit(harmonic(k), 1).subs(n, Integer(-1)) == ZERO


def test_harmonic_over_k() -> None:
    value = _doit(harmonic(k)/k, 1)
    assert cancel(value - (harmonic(n)**2 + harmonic(n, 2))/2) == ZERO
    _agrees(harmonic(k)/k, 1, value)


def test_harmonic_times_rational_functions() -> None:
    for f, lower in [(harmonic(k)/(k*(k + 1)), 1), (harmonic(k)/((k + 1)*(k + 2)), 0), (harmonic(k)/(k + 1), 0),
                     (harmonic(k + 1)/(k + 2), 0)]:
        _agrees(f, lower, _doit(f, lower))
    # S_{2,1}(n), the sum of harmonic(k)/k**2, is no expression in harmonic numbers and its summand has no
    # reduction to fewer nested sums: it stays
    assert isinstance(Sum(harmonic(k)/k**2, (k, 1, n)).doit(), Sum)
    assert isinstance(Sum(harmonic(k)/(k + 1)**2, (k, 0, n)).doit(), Sum)


def test_symbolic_order() -> None:
    # (stayed unevaluated: the sum of harmonic(k, r) is (n + 1)*harmonic(n, r) - harmonic(n, r - 1) for every r)
    value = _doit(harmonic(k, r), 1)
    assert value == (n + 1)*harmonic(n, r) - harmonic(n, r - 1)
    for order in (Integer(3), Integer(-2), Rational(1, 2), Rational(17, 7)):
        _agrees(harmonic(k, r), 1, value, {r: order})
    for f, lower in [(k*harmonic(k, r), 1), (k**2*harmonic(k + 1, r), 0), (harmonic(k) + harmonic(k, r), 1)]:
        value = _doit(f, lower)
        for order in (Integer(3), Rational(17, 7)):
            _agrees(f, lower, value, {r: order})


def test_powers_of_a_symbolic_order() -> None:
    assert _doit(k**(-r), 1) == harmonic(n, r)
    _agrees(k**(-r), 1, harmonic(n, r), {r: Rational(17, 7)})
    assert _doit(1/sqrt(k), 1) == harmonic(n, Rational(1, 2))
    for f, lower in [(k/(k + 1)**r, 0), (k/sqrt(k + 1), 0), (1/sqrt(k), 1)]:
        _agrees(f, lower, _doit(f, lower), {r: Rational(17, 7)})
    # harmonic(n, -1/2) is the sum of sqrt(k) for n >= -2 only: the reversed ranges below, Karr's convention,
    # have defined terms (-I - sqrt(2)*I at n = -3) and harmonic(-3, -1/2) is undefined
    assert difference_field_sum(sqrt(k), k, 1, n) is None
    # a power of 0 is undefined: no closed form from k = 0
    assert difference_field_sum(k**(-r), k, 0, n) is None


def test_new_sums_with_powers_of_two() -> None:
    # (stayed unevaluated; the sum of 2**k/k has no closed form, the reduced sum has no harmonic number)
    value = _doit(2**k*harmonic(k), 1)
    assert _generic(value) == 2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))
    _agrees(2**k*harmonic(k), 1, value)
    for f, lower in [(2**k*harmonic(k), 0), (harmonic(k)/2**k, 1), (k*2**k*harmonic(k), 0),
                     (3**k*harmonic(k, 2), 1), (k*factorial(k)*harmonic(k), 1)]:
        value = _doit(f, lower)
        assert _generic(value).has(Sum)
        _agrees(f, lower, value)
    # a closed form needs no new sum
    f = binomial(2*k, k)*harmonic(k)/4**k
    value = _doit(f, 0)
    assert not value.has(Sum)
    _agrees(f, 0, value)


def test_new_sums_grouped_by_hypergeometric_term() -> None:
    # (the reduced summand (2*binomial(2*k, k)/4**k - 1)/(k + 1) - binomial(2*k, k)/(4**k*(k + 1)**2) was
    # summed term by term: -1/(k + 1) and 2*binomial(2*k, k)/(4**k*(k + 1)) have closed sums, which were
    # missed when the generators stayed in the denominators, giving three new sums)
    f = harmonic(k, 2) + binomial(2*k, k)*harmonic(k)/(4**k*(k + 1))
    value = _doit(f, 1)
    sums = [s for s in _generic(value).atoms(Sum)]
    assert sums == [Sum(binomial(2*j, j)/(4**j*(j + 1)**2), (j, 1, n))]
    _agrees(f, 1, value)
    # the summand of the new sum factored and shifted to the simplest binomial
    f = (2*k + 1)*harmonic(k + 1) + binomial(2*k, k)*harmonic(k, 2)/(4**k*(k + 1))
    value = _doit(f, 1)
    assert [s for s in _generic(value).atoms(Sum)] == [Sum((2*j + 1)*binomial(2*j, j)/(4**j*(j + 1)**3), (j, 1, n))]
    _agrees(f, 1, value)


def test_karr_sum_new_sums() -> None:
    assert karr_sum(2**k*harmonic(k), (k, 1, n)) is None
    value = karr_sum(2**k*harmonic(k), (k, 1, n), new_sums=True)
    assert value == 2*2**n*harmonic(n) - Sum(2**j/j, (j, 1, n))
    # no reduction: the coefficient of harmonic(k) has no sum in the field
    assert karr_sum(harmonic(k)/k**2, (k, 1, n), new_sums=True) is None
    assert karr_sum(2**k*harmonic(k)**2, (k, 1, n), new_sums=True) is None


def test_binomial_times_harmonic() -> None:
    # Schneider's extension: creative telescoping with harmonic numbers, the answer with a new sum
    f = binomial(n, k)*harmonic(k)
    value = _doit(f, 0)
    assert _generic(value) == 2**n*(harmonic(n) - Sum(1/(j*2**j), (j, 1, n)))
    _agrees(f, 0, value)
    for f in (binomial(n, k)**2*harmonic(k), k*binomial(n, k)*harmonic(k)):
        _agrees(f, 0, _doit(f, 0))
    f = harmonic(k)/(n + 1 - k)
    value = _doit(f, 1)
    assert cancel(value - harmonic(n + 1)**2 + harmonic(n + 1, 2)) == ZERO
    _agrees(f, 1, value)


def test_the_empty_range_of_a_definite_sum() -> None:
    # the closed form -1/n of creative telescoping holds for n >= 1: it was 1 at n = -1, the empty sum
    f = (-1)**k*binomial(n, k)*harmonic(k)
    value = _doit(f, 0)
    assert _generic(value) == -1/n
    assert value.subs(n, Integer(-1)) == ZERO
    assert value.subs(n, Integer(0)) == ZERO
    _agrees(f, 0, value)


def test_limits_without_symbols() -> None:
    # (a sum of more than 100 terms: summed with a symbolic upper limit, then at the limit)
    value = Sum(harmonic(k), (k, 1, 150)).doit()
    assert value == 151*harmonic(Integer(150)) - 150
    value = Sum(2**k*harmonic(k), (k, 1, 120)).doit()
    assert value == sum((2**Integer(i)*harmonic(Integer(i)) for i in range(1, 121)), ZERO)


def _karr_direct(f: Expr, lower: int, upper: int) -> Optional[Expr]:
    """The sum term by term under Karr's convention, ``None`` if a term is
    undefined."""
    sign, first, last = (1, lower, upper) if upper >= lower - 1 else (-1, upper + 1, lower - 1)
    total: Expr = ZERO
    for i in range(first, last + 1):
        term = as_expr(f._xreplace_evaluated({k: Integer(i)})).doit()
        if term.has(nan, zoo):
            return None
        total = total + term
    return sign*total


def test_symbolic_lower_limit() -> None:
    # (the sum of harmonic(k) from m to n was undefined at n = -1, the empty sum from 0 to -1 for instance, and
    # at the empty ranges m = n + 1 <= 0; the sum of k*harmonic(k + 1) at m = n = -1, the term at -1; the sum
    # from m - 1 stayed unevaluated, five of the seven points of the check having the term harmonic(-1))
    m = Symbol('m')
    for f, lower, upper in [(harmonic(k), m, n), (harmonic(k), m + 1, n), (harmonic(k)**2, m, n + 2),
                            (k*harmonic(k + 1), m, n), (harmonic(k), m - 1, n)]:
        value = Sum(f, (k, lower, upper)).doit()
        assert not isinstance(value, Sum)
        for M in range(-3, 4):
            for N in range(-5, 5):
                a, b = as_expr(lower.subs(m, Integer(M))), as_expr(upper.subs(n, Integer(N)))
                assert isinstance(a, Integer) and isinstance(b, Integer)
                direct = _karr_direct(f, a.p, b.p)
                if direct is not None:
                    assert as_expr(value.subs({m: Integer(M), n: Integer(N)})).doit() == direct, (f, M, N)


def test_the_method_refuses_other_sums() -> None:
    assert difference_field_sum(sin(k), k, 1, n) is None
    assert difference_field_sum(2**k/k, k, 1, n) is None
    assert difference_field_sum(harmonic(k)/2**k, k, 1, n) is not None
    # (infinite sums are another method's)
    assert difference_field_sum(harmonic(k)/2**k, k, 1, oo) is None


def test_reduce() -> None:
    F, p = rational_pisigma_field(k).add_pi(2, 2**k)
    F, h = F.add_sigma(1/(k + 1), harmonic(k))
    f = F.from_expr(p*h)
    reduced = F.reduce(f)
    assert reduced is not None
    g, rest = reduced
    assert F.sigma(g) - g + rest == f
    assert F.level_of(rest) < F.level and F.sum_depth(rest) == 0 and F.sum_depth(f) == 1
    # a summand which telescopes has no rest
    reduced = F.reduce(F.from_expr(h))
    assert reduced is not None and reduced[1] == F.zero
    # the coefficient of harmonic(k) in harmonic(k)/k**2 does not telescope: no reduction
    assert F.reduce(F.from_expr(h/k**2)) is None
    # a Pi-extension on top is not reduced
    E, t = rational_pisigma_field(k).add_sigma(1/(k + 1), harmonic(k))
    E, q = E.add_pi(2, 2**k)
    assert E.reduce(E.from_expr(t*q)) is None


def test_sum_depth() -> None:
    F, h = rational_pisigma_field(k).add_sigma(1/(k + 1), harmonic(k))
    F, s = F.add_sigma((h + 1/(k + 1))/(k + 1), Sum(harmonic(j)/j, (j, 1, k)))
    assert [F.sum_depth(F.from_expr(e)) for e in (k, h, s, h*s, 1/k)] == [0, 1, 2, 2, 0]
