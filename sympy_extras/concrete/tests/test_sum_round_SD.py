"""Summation round, task SD: hypergeometric closed forms and their
presentation (factorials and binomials, Vandermonde's identity for every
m, the values of hypergeometric functions at points other than 1, the
terminating series at integers)."""
from __future__ import annotations

from itertools import product

import mpmath

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.presentation import combinatorial_form
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import and_
from sympy_extras.core.relational import ge, gt
from sympy_extras.functions import asinh, binomial, factorial, gamma, rf
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.functions.special.gamma_functions import Gamma
from sympy_extras.functions.special.hyper import Hyper, hyper
from sympy_extras.simplify.hyperexpand import hyperexpand

k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
m = Symbol('m', integer=True, nonnegative=True)
p = Symbol('p', integer=True, nonnegative=True)
j = Symbol('j', integer=True)
x = Symbol('x')
a, b, c, d = Symbol('a'), Symbol('b'), Symbol('c'), Symbol('d')
R = Rational


def direct(f: Expr, low: int, high: int) -> Expr:
    """The sum of the terms of ``f`` from ``low`` to ``high`` (Karr's
    convention: 0 for ``high = low - 1``)."""
    total: Expr = Integer(0)
    for value in range(low, high + 1):
        total = total + f.subs(k, Integer(value))
    return total


def agrees_at(f: Expr, low: Expr, high: Expr, value: Expr, symbols: list[Symbol], points: range) -> bool:
    """Whether ``value`` is the exact sum of ``f`` from ``low`` to ``high``
    at every point of ``points**len(symbols)``."""
    for point in product(points, repeat=len(symbols)):
        rule: dict[Symbol, Expr] = {s: Integer(v) for s, v in zip(symbols, point)}
        lo, hi = low.subs(rule), high.subs(rule)
        assert isinstance(lo, Integer) and isinstance(hi, Integer)
        if direct(f.subs(rule), lo.p, hi.p) != value.subs(rule):
            return False
    return True


def rational(t: Expr) -> mpmath.mpf:
    assert isinstance(t, Rational)
    return mpmath.mpf(t.p)/t.q


def close(u: Expr, v: complex, tolerance: float = 1e-20) -> bool:
    value = numeric_value(u, 100)
    return value is not None and abs(complex(value) - v) < tolerance*max(1.0, abs(v))


# ---------------------------------------------------------------------
# factorials and binomials

def test_central_binomial_is_a_binomial() -> None:
    # was gamma(2*n + 1)/gamma(n + 1)**2
    f = binomial(n, k)**2
    s = summation(f, (k, 0, n))
    assert s == binomial(2*n, n)
    assert agrees_at(f, Integer(0), n, s, [n], range(0, 7))


def test_dixon_alternating_cubes() -> None:
    # was 4**n*sqrt(pi)*gamma(3*n + 1)/(gamma(1/2 - n)*gamma(n + 1)**2*gamma(2*n + 1))
    f = (-1)**k*binomial(2*n, k)**3
    s = summation(f, (k, 0, 2*n))
    assert s == (-1)**n*factorial(3*n)/factorial(n)**3
    assert not s.has(Gamma)
    assert agrees_at(f, Integer(0), 2*n, s, [n], range(0, 5))


def test_weighted_squares() -> None:
    # was Piecewise((0, Eq(n, 0)), (n*factorial(n)*gamma(2*n)/(factorial(n - 1)*gamma(n + 1)**2), True))
    f = k*binomial(n, k)**2
    s = summation(f, (k, 0, n))
    assert not s.has(Gamma)
    assert agrees_at(f, Integer(0), n, s, [n], range(0, 7))
    # was Piecewise((factorial(n)**2*gamma(2*n - 1)/(factorial(n - 1)**2*gamma(n)**2), n > 1/2), (Sum(...), True))
    f = k**2*binomial(n, k)**2
    s = summation(f, (k, 0, n))
    assert isinstance(s, Piecewise) and s.args[0].expr == n**2*binomial(2*n - 2, n - 1)
    assert agrees_at(f, Integer(0), n, s, [n], range(1, 7))


def test_vandermonde_shapes() -> None:
    # Vandermonde's identity in other shapes: gamma(3*n + 1)*binomial(2*n, n)*... before
    f = binomial(n, k)*binomial(2*n, n - k)
    s = summation(f, (k, 0, n))
    assert s == binomial(3*n, n)
    assert agrees_at(f, Integer(0), n, s, [n], range(0, 6))
    f = binomial(m, k)*binomial(n, k)
    s = summation(f, (k, 0, n))
    assert s == binomial(m + n, n)
    assert agrees_at(f, Integer(0), n, s, [m, n], range(0, 6))


def test_integer_of_unknown_sign() -> None:
    # the branch n >= 0 of an integer n: gamma(2*n + 1)/gamma(n + 1)**2 before
    i = Symbol('i', integer=True)
    s = summation(binomial(i, k)**2, (k, 0, i))
    assert isinstance(s, Piecewise)
    # (known bugs, batch 31: the terms vanish below k = 0, so that Karr's sums for i <= -1 are the case 0 before
    # it, and the branch of the closed form holds at every other integer)
    assert s.args[0].expr == 0 and s.args[-1].expr == binomial(2*i, i)
    for v in range(0, 6):
        assert s.subs(i, v) == direct(binomial(Integer(v), k)**2, 0, v)
    for v in range(-4, 0):
        assert s.subs(i, v) == -direct(binomial(Integer(v), k)**2, v + 1, -1)


def test_combinatorial_form_keeps_values() -> None:
    q = Symbol('q', integer=True, positive=True)
    half = R(1, 2)
    cases: list[tuple[Expr, Expr]] = [
        (gamma(2*n + 1)/gamma(n + 1)**2, binomial(2*n, n)),
        (gamma(m + n + 1)/(gamma(m + 1)*gamma(n + 1)), binomial(m + n, n)),
        (gamma(n + half)/(sqrt(pi)*gamma(n + 1)), binomial(2*n, n)/4**n),
        (q**2*gamma(2*q)/gamma(q + 1)**2, q*binomial(2*q - 1, q - 1)),
        (gamma(3*n + 1)*factorial(n)/(gamma(2*n + 1)*gamma(n + 1)**2), binomial(3*n, n)),
        (rf(-n, n)/factorial(n), (-1)**n),
        (rf(-n, n)/rf(half - n, n), 4**n/binomial(2*n, n)),
        (rf(m + 1, n)/factorial(n), binomial(m + n, n)),
        (gamma(q + 3)*gamma(q)/gamma(q + 1)**2, (q + 1)*(q + 2)/q),
    ]
    for given, expected in cases:
        assert combinatorial_form(given) == expected
        for v, w in product(range(0, 5), range(1, 5)):
            rule = {n: Integer(v), m: Integer(v + 1), q: Integer(w)}
            assert given.subs(rule) == expected.subs(rule)


def test_combinatorial_form_keeps_poles() -> None:
    # a gamma function whose argument may be a pole stays: its cases are found as before
    e = gamma(2*j + 1)/gamma(j + 1)**2
    assert combinatorial_form(e) == e
    # not a half-integer gamma alone, which would become two factorials
    assert combinatorial_form(m*gamma(n + R(1, 2))) == m*gamma(n + R(1, 2))
    # gamma(n) is a pole at n = 0: kept beside the quotient of the others
    assert combinatorial_form(gamma(n + 3)*gamma(n)/gamma(n + 1)**2) == (n + 1)*(n + 2)*gamma(n)/factorial(n)
    # under the condition of a branch: j >= 0 there
    branch = piecewise((e, and_(ge(j, -1), gt(j, -R(1, 2)))), (Integer(0), True))
    shown = combinatorial_form(branch)
    assert isinstance(shown, Piecewise) and shown.args[0].expr == binomial(2*j, j)
    # a condition in two symbols: m = n + d with d >= 0
    two = piecewise((binomial(m, n)*gamma(m - n + 1)*gamma(m + n + 1)/gamma(m + 1)**2, gt(m - n, -1)), (Integer(0), True))
    shown = combinatorial_form(two)
    assert isinstance(shown, Piecewise) and shown.args[0].expr == binomial(m + n, n)


# ---------------------------------------------------------------------
# Vandermonde's identity for every m

def test_vandermonde_for_every_m() -> None:
    # was Piecewise((binomial(m, n)*gamma(m - n + 1)*gamma(m + n + 1)/gamma(m + 1)**2, m - n > -1), (Sum(...), True)):
    # the series from k = 0 has the lower parameter m - n + 1, a nonpositive integer for m < n, where the first
    # n - m terms are 0; the sum in the reverse order has none
    f = binomial(n, k)*binomial(m, n - k)
    s = summation(f, (k, 0, n))
    assert s == binomial(m + n, n)
    assert agrees_at(f, Integer(0), n, s, [m, n], range(0, 7))


def test_vandermonde_integer_m() -> None:
    # for an integer m of any sign the sum is the polynomial rf(m + 1, n)/n! (binomial(m + n, n) for m >= 0)
    i = Symbol('i', integer=True)
    f = binomial(n, k)*binomial(i, n - k)
    s = summation(f, (k, 0, n))
    assert s == rf(i + 1, n)/factorial(n)
    for v, w in product(range(-4, 5), range(0, 5)):
        assert s.subs({i: v, n: w}) == direct(f.subs({i: Integer(v), n: Integer(w)}), 0, w)


def test_both_ends_zero_keeps_the_rest() -> None:
    # binomial(m, k)*binomial(p, n - k): the series from 0 needs p >= n, the reversed one m >= n; neither holds for
    # all the parameters, and the series from 0 is kept (with its condition), the sum where it fails
    f = binomial(m, k)*binomial(p, n - k)
    s = summation(f, (k, 0, n))
    for vm, vp, vn in product(range(0, 4), repeat=3):
        value = s.subs({m: vm, p: vp, n: vn})
        if not value.has(Sum):
            assert value == binomial(vm + vp, vn) == direct(f.subs({m: vm, p: vp, n: vn}), 0, vn)


# ---------------------------------------------------------------------
# terminating series where Gauss's formula is undefined

def test_chu_vandermonde() -> None:
    # was left a sum: Gauss's formula for hyper((-n, n + 1), (1,), 1) was zoo/gamma(-n)
    f = (-1)**k*binomial(n, k)*binomial(n + k, k)
    s = summation(f, (k, 0, n))
    assert s == (-1)**n
    assert agrees_at(f, Integer(0), n, s, [n], range(0, 7))
    assert hyperexpand(hyper((-n, n + 1), (1,), 1)) == rf(-n, n)/factorial(n)


def test_series_ending_at_the_upper_limit() -> None:
    # was left a sum: the terms beyond n are 0/0, and the series of the tail nan
    f = binomial(n, k)**2/binomial(2*n, 2*k)
    s = summation(f, (k, 0, n))
    assert s == 4**n/binomial(2*n, n)
    assert agrees_at(f, Integer(0), n, s, [n], range(0, 7))


# ---------------------------------------------------------------------
# hypergeometric values at points other than 1

def test_inverse_central_binomials_squared() -> None:
    # was hyper((1, 1, 1), (3/2, 2), 1/4)/2: z*3F2(1, 1, 1; 3/2, 2; z) = asin(sqrt(z))**2
    assert summation(1/(k**2*binomial(2*k, k)), (k, 1, oo)) == pi**2/18
    alternating = summation((-1)**k/(k**2*binomial(2*k, k)), (k, 1, oo))
    assert alternating == -2*asinh(R(1, 2))**2
    expected = complex(mpmath.nsum(lambda t: (-1)**t/(t**2*mpmath.binomial(2*t, t)), [1, mpmath.inf]))
    assert close(alternating, expected)
    assert summation(4**k/(k**2*binomial(2*k, k)), (k, 1, oo)) == pi**2/2
    general = summation(x**k/(k**2*binomial(2*k, k)), (k, 1, oo))
    assert not general.has(Hyper)
    assert close(general.subs(x, 3), complex(mpmath.nsum(lambda t: 3**t/(t**2*mpmath.binomial(2*t, t)),
                                                          [1, mpmath.inf])))
    # the other central binomial sums (2F1, which hyperexpand had)
    assert summation(1/(k*binomial(2*k, k)), (k, 1, oo)) == sqrt(3)*pi/9
    assert summation(binomial(2*k, k)/(4**k*(2*k - 1)), (k, 1, oo)) == 1
    assert summation(k/binomial(2*k, k), (k, 1, oo)) == 2*sqrt(3)*pi/27 + R(2, 3)


def test_asin_squared_formula_and_its_shifts() -> None:
    z = Symbol('z')
    half = R(1, 2)
    assert hyperexpand(hyper((1, 1, 1), (R(3, 2), 2), z)).has(Hyper) is False
    for ap, bq, at in [((1, 1, 1), (R(3, 2), 2), R(3, 4)), ((1, 1, 1), (R(3, 2), 2), Integer(-3)),
                       ((1, 1, 1), (R(3, 2), 2), Integer(3)), ((1, 1, 1), (R(5, 2), 2), R(1, 4)),
                       ((1, 1, 2), (R(3, 2), 3), R(1, 4)), ((1, 1, 1), (half, 2), R(1, 4)),
                       ((2, 2, 2), (R(3, 2), 3), R(1, 4))]:
        value = hyperexpand(hyper(ap, bq, at))
        assert not value.has(Hyper), (ap, bq, at)
        expected = complex(mpmath.hyper([mpmath.mpf(t.p)/t.q if isinstance(t, Rational) else t for t in ap],
                                        [mpmath.mpf(t.p)/t.q if isinstance(t, Rational) else t for t in bq],
                                        mpmath.mpf(at.p)/at.q))
        assert close(value, expected, 1e-15), (ap, bq, at)


def test_gauss_second_theorem_and_bailey_from_sums() -> None:
    # the terms with 2**k and rising factorials of symbols were no hypergeometric terms: the signs (-1)**k of the
    # rewritten rising factorials made (-2)**(-k - 1) with the power of 2 (SymPy's hypersimp has the same)
    gauss2 = rf(a, k)*rf(b, k)/(rf((a + b + 1)/2, k)*factorial(k)*2**k)
    assert gauss2.is_hypergeometric(k) is True
    s = summation(gauss2, (k, 0, oo))
    assert not isinstance(s, Sum)
    value = s.subs({a: R(1, 3), b: R(1, 5)})
    expected = complex(mpmath.hyp2f1(mpmath.mpf(1)/3, mpmath.mpf(1)/5, (mpmath.mpf(1)/3 + mpmath.mpf(1)/5 + 1)/2,
                                     mpmath.mpf(1)/2))
    assert close(value, expected, 1e-15)
    bailey = rf(a, k)*rf(1 - a, k)/(rf(c, k)*factorial(k)*2**k)
    s = summation(bailey, (k, 0, oo))
    assert not isinstance(s, Sum)
    value = s.subs({a: R(1, 3), c: R(7, 4)})
    expected = complex(mpmath.hyp2f1(mpmath.mpf(1)/3, mpmath.mpf(2)/3, mpmath.mpf(7)/4, mpmath.mpf(1)/2))
    assert close(value, expected, 1e-15)
    # Kummer, Dixon, Watson, Whipple at their points with numerical parameters, against mpmath's series
    third, fifth, seventh, half = R(1, 3), R(1, 5), R(1, 7), R(1, 2)
    cases: list[tuple[Expr, list[Expr], list[Expr], int]] = [
        (rf(third, k)*rf(fifth, k)*(-1)**k/(rf(1 + third - fifth, k)*factorial(k)),
         [third, fifth], [1 + third - fifth], -1),
        (rf(half, k)*rf(third, k)*rf(R(1, 4), k)/(rf(1 + half - third, k)*rf(1 + half - R(1, 4), k)*factorial(k)),
         [half, third, R(1, 4)], [1 + half - third, 1 + half - R(1, 4)], 1),
        (rf(third, k)*rf(fifth, k)*rf(seventh, k)/(rf((third + fifth + 1)/2, k)*rf(2*seventh, k)*factorial(k)),
         [third, fifth, seventh], [(third + fifth + 1)/2, 2*seventh], 1),
        (rf(third, k)*rf(1 - third, k)*rf(fifth, k)/(rf(R(6, 5), k)*rf(1 + 2*fifth - R(6, 5), k)*factorial(k)),
         [third, 1 - third, fifth], [R(6, 5), 1 + 2*fifth - R(6, 5)], 1),
    ]
    for f, ap, bq, at in cases:
        s = summation(f, (k, 0, oo))
        assert not s.has(Sum, Hyper), f
        expected = complex(mpmath.hyper([rational(t) for t in ap], [rational(t) for t in bq], at))
        assert close(s, expected, 1e-15), f


# ---------------------------------------------------------------------
# terminating series at integers

def test_franel_numbers() -> None:
    # hyper((-n, -n, -n), (1, 1), -1) stays (no closed form), but is its value at the integers n: it stayed
    # hyper((-3, -3, -3), (1, 1), -1) at n = 3
    s = summation(binomial(n, k)**3, (k, 0, n))
    assert s == hyper((-n, -n, -n), (1, 1), -1)
    franel = [1, 2, 10, 56, 346, 2252, 15184]
    assert [s.subs(n, v) for v in range(7)] == franel
    assert [direct(binomial(Integer(v), k)**3, 0, v) for v in range(7)] == franel
    assert close(s.subs(n, R(1, 2)), complex(mpmath.hyper([-0.5, -0.5, -0.5], [1, 1], -1)))
    big = s.subs(n, 60)
    assert isinstance(big, Integer) and big == direct(binomial(Integer(60), k)**3, 0, 60)


def test_terminating_hyper_values() -> None:
    assert hyper((-2,), (3,), R(1, 2)) == R(11, 16)
    assert hyper((-3, -R(3, 2)), (-R(1, 2),), -1) == 0
    # a lower parameter which divides by 0 before the end: kept
    assert isinstance(hyper((-3,), (-1,), 2), Hyper)
    # symbolic arguments: kept
    assert isinstance(hyper((-3,), (2,), x), Hyper)
