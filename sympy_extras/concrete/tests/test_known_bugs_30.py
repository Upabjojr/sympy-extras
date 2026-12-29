"""Regression tests of the known bugs, batch 30, in the sums: the constant
value of a sum below its range, where every term vanishes (Karr's
convention), and the sums found by creative telescoping. Every closed form
is compared with the terms added up."""
from __future__ import annotations

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.core.symbol import Dummy
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.gosper import _UPoly, _dispersion_set, _nonnegative_integer_roots, _resultant
from sympy_extras.concrete.qhyper import qbinomial, qpochhammer
from sympy_extras.concrete.qsums import q_product
from sympy_extras.concrete._sum_checks import term_at
from sympy_extras.functions import binomial, factorial, gamma, rf
from sympy_extras.polys.polytools import cancel

k = Symbol('k', integer=True)
n = Symbol('n', integer=True)


def _karr(f: Expr, low: int, high: int) -> Expr:
    """The sum of the terms from ``low`` to ``high``, by Karr's convention
    below the range: minus the terms from ``high + 1`` to ``low - 1``."""
    if high >= low:
        return add(*[term_at(f, k, Integer(j)) for j in range(low, high + 1)])
    return -add(*[term_at(f, k, Integer(j)) for j in range(high + 1, low)])


def _agrees(value: Expr, f: Expr, low: int, upper: Expr, values: range) -> None:
    for v in values:
        last = upper.subs(n, Integer(v))
        assert isinstance(last, Integer)
        direct = _karr(f, low, last.p)
        if direct.has(NaN, ComplexInfinity):
            continue
        at = value.subs(n, Integer(v))
        if at.has(Sum):
            # (a branch left unevaluated, at a number of terms)
            at = at.doit()
        assert not at.has(NaN, ComplexInfinity, Sum), (f, low, upper, v, at)
        if (at - direct).expand() != 0:
            # (hyper((0, 2), (), -1/2) is 1, unevaluated)
            difference = reliable_complex(at - direct, 20)
            assert difference is not None and abs(difference) < 1e-15, (f, low, upper, v, at, direct)


def test_constant_below_the_range() -> None:
    # the sum of rf(1/2, k)/factorial(k + 1) from 0 to n had the cases n = -2
    # and n = -3 only: its closed form, (2*(n + 1)! - (2*n + 1)*rf(1/2,
    # n))/(n + 1)!, is zoo/zoo for n <= -2, where every term of the reversed
    # range vanishes but the one at k = -1, and the sum is 2
    f = rf(Rational(1, 2), k)/factorial(k + 1)
    value = Sum(f, (k, 0, n)).doit()
    assert value.subs(n, Integer(-4)) == 2 and value.subs(n, Integer(-30)) == 2
    _agrees(value, f, 0, n, range(-12, 9))
    for summand in (gamma(k + Rational(1, 2))/gamma(k + 2), (k**2 + 1)/factorial(k + 2),
                    2**k*k/factorial(k + 1), rf(Rational(1, 3), k)/factorial(k + 2)):
        for low, upper in ((0, n), (1, n + 2), (-1, n - 1)):
            _agrees(Sum(summand, (k, low, upper)).doit(), summand, low, upper, range(-12, 6))


def test_no_constant_beyond_an_undefined_term() -> None:
    # (the term at k = -3 of 1/((k + 3)*k!) is 1/(0*zoo): no value below n = -3)
    f = 1/((k + 3)*factorial(k)) - 1/factorial(k + 1)
    value = Sum(f, (k, 0, n)).doit()
    _agrees(value, f, 0, n, range(-3, 6))
    assert not isinstance(value.subs(n, Integer(-5)), Integer)


def test_creative_telescoping_in_doit() -> None:
    # Sum.doit did not try creative telescoping: these sums stayed
    # unevaluated (the Vandermonde convolution of rising factorials)
    a, b = Symbol('a'), Symbol('b')
    m = Symbol('m', integer=True, nonnegative=True)
    cases = ((rf(a, k)*rf(b, m - k)*binomial(m, k), m, rf(a + b, m)),
             (rf(a, k)*rf(b, m - k)/(factorial(k)*factorial(m - k)), m, rf(a + b, m)/factorial(m)),
             (k*rf(a, k)*rf(b, m - k)*binomial(m, k), m, a*m*rf(a + b + 1, m - 1)),
             (rf(a, k)*rf(b, 2*m - k)*binomial(2*m, k), 2*m, rf(a + b, 2*m)))
    for f, upper, expected in cases:
        value = Sum(f, (k, 0, upper)).doit()
        assert not value.has(Sum), (f, value)
        for p, r in ((Rational(2, 7), Rational(-5, 3)), (Rational(9, 4), Rational(1, 6))):
            for v in range(0, 11):
                at = {m: Integer(v), a: p, b: r}
                last = upper.subs(at)
                assert isinstance(last, Integer)
                direct = add(*[term_at(f.subs(at), k, Integer(j)) for j in range(0, last.p + 1)])
                assert (value.subs(at) - direct).expand() == 0, (f, v, p, r)
                assert (expected.subs(at) - direct).expand() == 0, (f, v, p, r)
    # an integer n of either sign: the closed form for n >= 0, Karr's sums below
    # (rf(a + b, 2*n) was given for every n: it is not 0 at n = -1)
    for upper in (n, 2*n):
        f = rf(a, k)*rf(b, upper - k)*binomial(upper, k)
        value = Sum(f, (k, 0, upper)).doit()
        assert value.subs({n: Integer(2)}) == rf(a + b, upper.subs(n, Integer(2)))
        for p, r in ((Rational(2, 7), Rational(-5, 3)), (Integer(2), Rational(1, 3))):
            for v in range(-4, 5):
                at = {a: p, b: r, n: Integer(v)}
                last = upper.subs(at)
                assert isinstance(last, Integer)
                direct = _karr(f.subs(at), 0, last.p)
                if direct.has(NaN, ComplexInfinity):
                    continue
                closed = value.subs(at)
                if closed.has(Sum):
                    closed = closed.doit()
                assert (closed - direct).expand() == 0, (upper, p, r, v, closed, direct)


def test_q_dixon() -> None:
    # the q-Dixon sum had no closed form: the q-Zeilberger algorithm finds no
    # recurrence of order 1 or 2 for its term; the symmetrized term (Paule's
    # creative symmetrizing) has one of order 1, whose ratio has the factor
    # 1 + q**(n + 1) + q**(2*n + 2)
    q = Symbol('q')
    m = Symbol('m', integer=True, nonnegative=True)
    expected = qpochhammer(q, q, 3*m)/qpochhammer(q, q, m)**3
    for f, low, upper in (((-1)**k*q**(k*(3*k + 1)/2)*qbinomial(2*m, m + k, q)**3, -m, m),
                          ((-1)**(k - m)*q**((k - m)*(3*(k - m) + 1)/2)*qbinomial(2*m, k, q)**3, Integer(0), 2*m)):
        value = Sum(f, (k, low, upper)).doit()
        assert value == expected, value
        for v in range(0, 5):
            at = {m: Integer(v)}
            first, last = low.subs(at), upper.subs(at)
            assert isinstance(first, Integer) and isinstance(last, Integer)
            direct = add(*[term_at(f.subs(at), k, Integer(j)) for j in range(first.p, last.p + 1)])
            assert cancel(direct - expected.subs(at)) == 0, v


def test_geometric_factors_in_q_products() -> None:
    q = Symbol('q')
    assert q_product(1 + q**(n + 1) + q**(2*n + 2), n, q) == qpochhammer(q**3, q**3, n)/qpochhammer(q, q, n)
    # the product checked term by term
    value = q_product(2 + 2*q**(2*n) + 2*q**(4*n) + 2*q**(6*n), n, q, 1)
    assert value is not None
    for v in range(1, 5):
        direct: Expr = Integer(1)
        for j in range(1, v):
            direct = direct*(2 + 2*q**(2*j) + 2*q**(4*j) + 2*q**(6*j))
        assert cancel(value.subs(n, Integer(v)) - direct) == 0, v


def test_dispersion_from_factors() -> None:
    # the dispersion of Gosper's normal form from the irreducible factors is
    # the set of the nonnegative integer roots of the resultant, which took a
    # minute for the symbolic Pfaff-Saalschutz sum
    a, b, c, x = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('x')
    pairs = (((x + a)*(x + 3)*(x**2 + b), (x + a - 2)*(x - 1)*((x + 5)**2 + b)),
             ((2*x + a)*(x + 1)**2, (2*x + a + 6)*(x + 4)*(x**2 + 1)),
             (x**2 + a*x + 1, (x + 3)**2 + a*(x + 3) + 1))
    for p, r in pairs:
        A, B = _UPoly.of(p, x).monic(), _UPoly.of(r, x).monic()
        h = Dummy('h')
        assert _dispersion_set(A, B, x) == _nonnegative_integer_roots(_resultant(A, B.shift(h)), h), (p, r)
    # the factors of the Pfaff-Saalschutz ratio (the resultant took a minute): no shift
    A = _UPoly.of((x - n)*(x + a)*(x + b), x)
    B = _UPoly.of((x + 1)*(x + c)*(x + 1 + a + b - c - n), x)
    assert _dispersion_set(A, B, x) == []
    assert _dispersion_set(A, _UPoly.of((x + a - 3)*(x - n - 2), x), x) == [2, 3]
