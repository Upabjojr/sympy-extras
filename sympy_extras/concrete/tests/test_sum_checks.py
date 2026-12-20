"""The checks of the closed forms of hypergeometric sums, against the
sums of their terms."""
from __future__ import annotations

from typing import Callable, Sequence

import mpmath

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo
from sympy_extras.core.add import add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import as_expr
from sympy_extras.core.logic import true
from sympy_extras.core.numbers import ComplexInfinity, NaN
from sympy_extras.concrete._sum_checks import partial_fraction_sum
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.karr import summation as karr_summation
from sympy_extras.concrete.summations import summation
from sympy_extras.core.power import Pow
from sympy_extras.functions import binomial, factorial, gamma, log, rf
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.piecewise import Piecewise

k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)


def _value(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, 120)
    assert value is not None, e
    return mpmath.mpc(value)


def test_infinite_sums_of_rational_functions() -> None:
    # the first four were nan (SymPy 1.14 too): hyperexpand takes the argument 1 in each term of its formula; the
    # others had log(1 - exp_polar(4*I*pi/3)), which has no numerical value
    assert (Sum(1/((k + half)*(k + 2)), (k, 0, oo)).doit() - Rational(2, 3) - 4*log(2)/3).expand() == 0
    for f in (1/((k + half)*(k + 2)), 1/((k + half)*(k + Rational(3, 2))*(k + 2)), 1/((k + quarter)*(k + third)*(k + 3*half)),
              gamma(k + half)*gamma(k + 1)/(gamma(k + 3*half)*gamma(k + 3)),
              1/((k + third)*(k + 2)), 1/((k + quarter)**2*(k + 3)), (-1)**k/((k + third)**2*(k + 2))):
        found = Sum(f, (k, 0, oo)).doit()
        assert not found.has(Sum, NaN), f
        with mpmath.workdps(30):
            terms = [_value(f.subs(k, j)) for j in range(400)]
            # Richardson's extrapolation of the partial sums (of their means for the alternating one)
            partial = {m: mpmath.fsum(terms[:m]) for m in (99, 100, 199, 200, 399, 400)}
            means = [(partial[m] + partial[m - 1])/2 if f.has((-1)**k) else partial[m] for m in (100, 200, 400)]
            first = [2*means[1] - means[0], 2*means[2] - means[1]]
            assert abs((4*first[1] - first[0])/3 - _value(found)) < 1e-5, (f, found)


def test_sum_at_one_with_cancelled_logarithms() -> None:
    # -6/25 - 4*log(2)/25 + pi**2/5 = 1.6230 in SymPy 1.14 too: hyperexpand cancelled log(1 - sqrt(z)) with
    # log(1 - z) at z = 1, whose difference tends to -log(2)
    found = Sum(1/((k + half)**2*(k + 3)), (k, 0, oo)).doit()
    with mpmath.workdps(30):
        want = mpmath.nsum(lambda j: 1/((j + mpmath.mpf(1)/2)**2*(j + 3)), [0, mpmath.inf])
        assert abs(_value(found) - want) < 1e-12


def test_rational_sum() -> None:
    assert partial_fraction_sum(1/(k + half), k, 0, oo) is None  # (divergent)
    assert partial_fraction_sum(k/(k + half), k, 0, oo) is None
    assert partial_fraction_sum(1/((k - 2)*(k + half)), k, 0, oo) is None  # (a pole in the range)
    assert partial_fraction_sum(1/(k**2 + 1), k, 0, oo) is None  # (no rational poles)
    found = partial_fraction_sum(1/((k - 2)*(k + half)), k, 3, n)
    assert found is not None
    for size in range(2, 8):  # (from the empty sum on)
        exact = add(*[Integer(1)/((j - 2)*(j + half)) for j in range(3, size + 1)])
        assert abs(_value(found.subs(n, size) - exact)) < 1e-30


def test_finite_sums_at_the_integers() -> None:
    # gamma(1 - n/2)/(gamma(1 - n)*gamma(n/2 + 1)) was the first one: undefined for every even n; the second one
    # had lerchphi(1, 1, n + 3), which is infinite
    z = Symbol('z')
    for f, low in (((-1)**k*binomial(n, k)**2, 0), (k/((k + 1)**2*(k + 3)), 1), (1/((k + third)*(k + 2)), 0),
                   ((-1)**k*binomial(n, k)**2, 1), ((-1)**k*binomial(n, k)/(k + z), 1)):
        found = Sum(f, (k, low, n)).doit()
        assert not found.has(Sum), f
        for size in range(1, 8):
            at = found.subs(n, size).subs(z, Rational(7, 5))
            assert not at.has(NaN, ComplexInfinity)
            exact = add(*[f.subs(n, size).subs(k, j).subs(z, Rational(7, 5)) for j in range(low, size + 1)])
            assert abs(_value(at - exact)) < 1e-30, (f, found, size)
    assert Sum((-1)**k*binomial(n, k)**2, (k, 0, n)).doit().subs(n, 0) == 1
    assert not Sum(1/((k + third)*(k + 2)), (k, 0, n)).doit().has(I)


def test_binomial_theorem_at_zero() -> None:
    # b**n*(1 + z/b)**n, undefined at b = 0, where the sum is z**n
    b, z = Symbol('b'), Symbol('z')
    assert Sum(binomial(n, k)*z**k*b**(n - k), (k, 0, n)).doit() == (b + z)**n


def test_empty_sums() -> None:
    # n*(2**n/n - 1/n) and a formula with (z + 1)/(n*z), undefined for n = 0, where the sums are empty
    z = Symbol('z')
    assert Sum(binomial(n, k), (k, 1, n + 1)).doit() == 2**n - 1
    assert Sum(binomial(n, k), (k, 1, n)).doit().subs(n, 0) == 0
    found = Sum((-1)**k*binomial(n, k)/(k + z), (k, 1, n)).doit()
    for size in range(4):
        exact = add(*[((-1)**k*binomial(n, k)/(k + z)).subs(n, size).subs(k, j) for j in range(1, size + 1)])
        assert abs(_value((found - exact).subs(z, Rational(7, 5)).subs(n, size))) < 1e-25


def _check_parametric(f: Expr, low: int, found: Expr, parameter: Symbol, values: Sequence[Expr],
                      everywhere: bool = False) -> None:
    """``found``, the sum of ``f`` from ``low`` to ``n``, at values of the
    parameter: no number where a term is undefined, the sum of the terms
    elsewhere (or undefined there, unless ``everywhere``)."""
    for value in values:
        for size in (0, 1, 2, 4):
            terms = [as_expr(f.subs(k, j).subs({parameter: value, n: Integer(size)})) for j in range(low, size + 1)]
            at = as_expr(found.subs({parameter: value, n: Integer(size)}))
            if any(term.has(ComplexInfinity, NaN) for term in terms):
                assert at.has(ComplexInfinity, NaN, Sum), (f, value, size, at)
            elif everywhere or not at.has(Sum, NaN, ComplexInfinity):
                assert abs(_value(at) - _value(add(*terms))) < 1e-12, (f, value, size, at)


def test_a_pole_of_a_parameter_in_the_range() -> None:
    b = Symbol('b')
    values = [Integer(v) for v in (0, -1, -2, -3, -5, -7, 1, 2)] + [half]
    # the telescoped 1/b - 1/(b + n + 1) was the answer for every b: it is -1 - 1/n at b = -1, where the sum has the
    # terms 1/0; gamma(b + k)/k! has infinite terms at b = -1 and the closed form (b + n)*gamma(b + n)/(b*n!) has not
    for f in (1/((b + k)*(b + k + 1)), 1/((b + k)*(b + k + 1)*(b + k + 2)), 1/((2*b + k)*(2*b + k + 1)),
              gamma(b + k)/gamma(k + 1), binomial(n, k)/(k + b)):
        for low in (0, 1):
            found = Sum(f, (k, low, n)).doit()
            _check_parametric(f, low, found, b, [v for v in values if low == 0 or v not in (0, -1)])
    infinite = Sum(1/((b + k)*(b + k + 1)), (k, 0, oo)).doit()
    # (it had the term 1/(b + oo))
    assert not infinite.has(1/(b + oo))
    assert infinite.subs(b, 2) == half and infinite.subs(b, half) == 2
    assert as_expr(infinite.subs(b, -3)).has(Sum)
    positive = Symbol('p', positive=True)
    assert Sum(1/((positive + k)*(positive + k + 1)), (k, 0, oo)).doit() == 1/positive


def test_a_pole_at_a_number_in_the_range() -> None:
    f = 1/((k - 3)*(k - 2))
    # -1/3, -67/198 and -1/3 - 1/(n - 2) (SymPy 1.14 too)
    assert isinstance(Sum(f, (k, 0, oo)).doit(), Sum)
    assert Sum(f, (k, 0, 200)).doit().has(NaN)
    found = Sum(f, (k, 0, n)).doit()
    assert found.subs(n, 1) == Rational(1, 6) + half
    assert as_expr(found.subs(n, 6)).has(NaN, Sum)
    assert Sum(f, (k, 4, oo)).doit() == 1


def test_closed_forms_at_the_poles_of_their_gamma_functions() -> None:
    z = Symbol('z')
    values = [Integer(v) for v in (0, -1, -2, -3, -4, -7, 1, 3)] + [half]
    # gamma(n + 1)*gamma(z + 1)/(z*gamma(n + z + 1)) was nan at z = -4, n = 3, where the sum is 1/4
    f = (-1)**k*binomial(n, k)/(k + z)
    found = Sum(f, (k, 0, n)).doit()
    assert as_expr(found.subs({z: -4, n: 3})) == quarter
    _check_parametric(f, 0, found, z, values, True)
    # b*lowergamma(b, 1/2)/gamma(b + 1) was 0 at b = 0, -1, ...: the sum was wrong there
    b = Symbol('b')
    f = half**k/factorial(b + k)
    found = Sum(f, (k, 0, n)).doit()
    assert not found.has(Sum)
    _check_parametric(f, 0, found, b, values, True)
    assert abs(_value(as_expr(Sum(f, (k, 0, oo)).doit().subs(b, 0))) - mpmath.exp(mpmath.mpf(1)/2)) < 1e-12
    # gamma(c + 1) in the numerator and in the denominator: undefined at c = -1, where the sum is not
    c = Symbol('c')
    f = gamma(k + 1)/gamma(c + k)
    _check_parametric(f, 1, Sum(f, (k, 1, n)).doit(), c, values)


def test_powers_of_a_parameter() -> None:
    z = Symbol('z')
    found = Sum(z**(-k), (k, 1, n)).doit()
    assert found.subs(z, 1) == n
    assert as_expr(found.subs({z: 0, n: 2})).has(NaN, ComplexInfinity)
    assert found.subs({z: 2, n: 2}) == Rational(3, 4)


def test_tail_of_a_terminating_sum_with_an_end_of_unknown_sign() -> None:
    # the tail had the factor binomial(n, n + 1), not evaluated for an integer n which may be -1: nan at z = -4 and
    # n = 3, where the sum is 1/4
    m, z = Symbol('n', integer=True), Symbol('z')
    found = Sum((-1)**k*binomial(m, k)/(k + z), (k, 0, m)).doit()
    assert not found.has(binomial(m, m + 1))
    assert as_expr(found.subs(z, -4)).subs(m, 3) == quarter
    for f in ((-1)**k*binomial(m, k)/(k + z), binomial(m, k)/(k + z), binomial(m, k)*z**k, k*binomial(m, k)*z**k,
              (-1)**k*binomial(m, k)/(k + z)**2):
        for low in (0, 1):
            total = Sum(f, (k, low, m)).doit()
            for value in (Integer(-9), Integer(3), half):
                for size in range(low, 6):
                    direct = add(*[as_expr(f.subs(k, j).subs({z: value, m: Integer(size)})) for j in range(low, size + 1)])
                    at = as_expr(total.subs(z, value)).subs(m, size)
                    assert not at.has(NaN, ComplexInfinity), (f, low, value, size)
                    assert abs(_value(as_expr(at.doit())) - _value(direct)) < 1e-12, (f, low, value, size)


def _check_at_points(summed: Callable[[Expr, tuple[Symbol, Integer, Symbol]], Expr], terms: Sequence[Expr], m: Symbol,
                     z: Symbol, at: Sequence[Expr]) -> None:
    """The sums of the terms from 0 and from 1 to ``m`` against the sums
    term by term, ``z`` substituted before ``m``."""
    for f in terms:
        for low in (0, 1):
            total = summed(f, (k, Integer(low), m))
            for value in at:
                for size in range(max(low, 1), 5):
                    direct = add(*[as_expr(f.subs(m, size).subs(k, j)).subs(z, value) for j in range(low, size + 1)])
                    found = as_expr(total.subs(z, value)).subs(m, size).doit()
                    assert (as_expr(found) - direct).expand() == 0, (f, low, value, size, total)


def test_zero_of_a_parameter_by_which_creative_telescoping_divides() -> None:
    # the value z**n*(Sum(1/(z**j*factorial(j)), (j, 1, n)) + 1)*factorial(n) was 0 at z = 0, where the sum is 1
    m, x, z = Symbol('n'), Symbol('x'), Symbol('z')
    f = binomial(m, k)*factorial(k)*z**k
    # (for an n which is not below 0: the sum is empty, 0, at n = -1)
    for g, point, value in ((f, z, 1), (f.subs(z, z - 1), z, 1), (f.subs(z, x*z), x, 1), (f*x**(m - k), z, x**m)):
        at = karr_summation(g, (k, 0, m)).subs(point, 1 if g == f.subs(z, z - 1) else 0)
        for size in range(4):
            assert at.subs(m, size) == as_expr(Integer(value) if isinstance(value, int) else value.subs(m, size))
        assert at.subs(m, -1).doit() == 0
    for n_ in (m, Symbol('n', integer=True)):
        g = binomial(n_, k)*factorial(k)
        _check_at_points(karr_summation, [g*z**k, g*(z - 1)**k, g/(z + 2)**k], n_, z,
                         [Integer(0), Integer(1), Integer(-1), half])


def test_poles_of_a_certificate_which_move_with_the_index() -> None:
    # the value had the factor n - 1/z and Sum(1/(z**j*(j*z - 1)*(j*z + z - 1)*factorial(j)), (j, 0, n - 1)): nan at
    # z = 1, and 0 at z = 1/2 and n = 2, where the sum is 2
    m, z = Symbol('n'), Symbol('z')
    _check_at_points(karr_summation, [k*binomial(m, k)*factorial(k)*z**k], m, z, [Integer(0), Integer(1), half, third])


def test_series_in_the_inverse_of_a_parameter_at_its_zero() -> None:
    # the condition had 1/Abs(z) < 1, a TypeError at z = 0; the sums from 1 had z**(n - 1)*(z*(1 + 1/z)**n - z), which
    # is 0 at z = 0 (0*zoo**n is 0), where the sum is 1
    z = Symbol('z')
    for m in (Symbol('n'), Symbol('n', integer=True), n):
        for summed in (summation, karr_summation):
            f = binomial(m, k)*z**(m - k)
            assert not any(node.base == abs_(z) for node in summed(f, (k, 0, m)).atoms(Pow) if isinstance(node, Pow))
            _check_at_points(summed, [f], m, z, [Integer(0), Integer(-1), Integer(3), half])


def test_isolated_values_at_which_the_closed_form_is_undefined() -> None:
    # ((z + 1)**(n + 1) - 1)/(z*(n + 1)), nan at z = 0, where the sum is 1; the same at the zeros of the other
    # denominators and of the lerchphi formula of z**k/((k + 1)*(k + 2)) at z = 1
    z = Symbol('z')
    at = [Integer(0), Integer(1), Integer(-1), half]
    for m in (Symbol('n'), Symbol('n', integer=True), n):
        b = binomial(m, k)
        _check_at_points(summation, [b*z**k/(k + 1), b*z**k/(k + 2), b*(-1)**k*z**k/(k + 1), b*z**k/((k + 1)*(k + 2)),
                                     b*(z - 1)**k/(k + 1), z**k/factorial(k + 1), z**(2*k)],
                         m, z, at)
        _check_at_points(summation, [z**k/((k + 1)*(k + 2))], m, z, at[:2])
    found = summation(binomial(n, k)*z**k/(k + 1), (k, 0, n))
    assert found.subs(z, 0) == 1 and not found.has(Sum)
    # no case for a value which the parameter does not have
    p = Symbol('p', positive=True)
    assert not summation(binomial(n, k)*p**k/(k + 1), (k, 0, n)).has(Piecewise)


def test_the_value_at_a_point_is_that_of_a_sum_with_terms() -> None:
    # the value 1 at z = 0 is that of the first term: the sum from 0 to -1 is 0
    for m in (Symbol('n'), Symbol('n', integer=True)):
        z = Symbol('z')
        found = as_expr(summation(binomial(m, k)*z**k/(k + 1), (k, 0, m)).subs(z, 0))
        assert found.subs(m, 3) == 1 and as_expr(found.subs(m, -1)).doit() == 0


def test_isolated_values_of_infinite_sums() -> None:
    # -log(1 - z)/z was nan at z = 0
    z = Symbol('z')
    for f, first in ((z**k/(k + 1), Integer(1)), (z**k/factorial(k + 2), half), (z**k/(k + 1)**2, Integer(1))):
        assert summation(f, (k, 0, oo)).subs(z, 0) == first
        assert summation(f, (k, 1, oo)).subs(z, 0) == 0


def test_a_small_end_in_a_branch_of_the_closed_form() -> None:
    # n*(3*hyper(...)/n - 3/n)/3 under (n >= 1) | ((n < 1) & (Abs(z) <= 1)), nan at n = 0 for a small z
    z = Symbol('z')
    for m in (Symbol('n'), Symbol('n', integer=True), n):
        found = as_expr(summation(binomial(m, k)*z**k/(2*k + 1), (k, 1, m)).subs(z, third))
        assert as_expr(found.subs(m, 0)).doit() == 0


def test_no_cases_when_they_are_not_asked_for() -> None:
    z = Symbol('z')
    for summed in (summation, karr_summation):
        assert not summed(binomial(n, k)*z**k/(k + 1), (k, 0, n), special_values=False).has(Piecewise)


def _direct(f: Expr, at: dict[Symbol, Expr], low: int, high: int) -> Expr:
    """The sum of the terms, 0 for ``high = low - 1`` and minus the terms
    between for a smaller ``high`` (Karr's convention)."""
    for s, v in at.items():
        f = as_expr(f.subs(s, v))
    if high >= low:
        return add(*[as_expr(f.subs(k, j)) for j in range(low, high + 1)])
    return -add(*[as_expr(f.subs(k, j)) for j in range(high + 1, low)])


def _check_the_sum(f: Expr, low: int, m: Symbol, z: Symbol, at: Sequence[Expr], sizes: Sequence[int]) -> None:
    """The closed forms by both functions against the terms, at each value
    of ``z`` and ``m`` where the terms are defined."""
    for total in (Sum(f, (k, low, m)).doit(), karr_summation(f, (k, low, m))):
        for value in at:
            for size in sizes:
                direct = _direct(f, {m: Integer(size), z: value}, low, size)
                if direct.has(NaN, ComplexInfinity):
                    continue
                for found in (total.subs(m, size).subs(z, value), total.subs(z, value).subs(m, size)):
                    closed = as_expr(as_expr(found).doit())
                    assert not closed.has(NaN, ComplexInfinity), (f, low, value, size, total)
                    assert abs(_value(closed) - _value(direct)) < 1e-12, (f, low, value, size, total)


def test_empty_sum_at_an_isolated_value_of_a_parameter() -> None:
    # the sum of (-1)**k*binomial(n, k)/(k + z) from 1 to n was nan at n = 0, z = -1, where it is empty
    z = Symbol('z')
    values = [Integer(i) for i in range(-3, 3)] + [half, -Rational(3, 2)]
    for m in (Symbol('n'), Symbol('n', integer=True), n):
        f = (-1)**k*binomial(m, k)/(k + z)
        assert summation(f, (k, 1, m)).subs(m, 0).subs(z, -1) == 0
        assert summation(f, (k, 1, m)).subs(z, -1).subs(m, 0) == 0
        _check_the_sum(f, 1, m, z, values, range(0, 4))


def test_empty_sum_at_the_zero_of_a_power() -> None:
    # n*z*(z + 1)**(n - 1) was nan at n = 0, z = -1
    z = Symbol('z')
    for m in (Symbol('n'), Symbol('n', integer=True), n):
        _check_the_sum(k*z**k*binomial(m, k), 1, m, z, [Integer(-1), Integer(0), Integer(1), half], range(0, 4))


def test_closed_forms_below_the_range() -> None:
    # the sums from 0 had the value of the closed form at n = -1 as well, where they are empty
    z = Symbol('z')
    values = [Integer(-2), Integer(0), Integer(1), Integer(2), half]
    for m in (Symbol('n'), Symbol('n', integer=True)):
        for f in (binomial(m, k)*z**k/(k + 1), (-1)**k*binomial(m, k)/(k + z), (-1)**k*binomial(m, k)/binomial(k + z, k)):
            _check_the_sum(f, 0, m, z, values, range(-1, 4))
    # nothing to state where the closed form holds below the range
    assert summation(k, (k, 1, Symbol('n'))).has(Piecewise) is False
    i, p, q = Symbol('i'), Symbol('p'), Symbol('q')
    assert summation(1/i**2, (i, p + 1, q)).has(Piecewise) is False


def test_poles_beyond_the_range() -> None:
    # lerchphi(1, 2, z + 1) - lerchphi(1, 2, n + z + 1) is nan at z = -3 and n = 1, 2, where the sum is a number, and
    # ((n + z)*gamma(n + z)/gamma(n + 1) - gamma(z + 1))/z was undefined at n = 0 for every integer z < 0
    z = Symbol('z')
    values = [Integer(i) for i in range(-4, 3)]
    for m in (Symbol('n'), Symbol('n', integer=True)):
        for f in (1/(k + z)**2, gamma(k + z)/gamma(k + 1), binomial(m, k)/(k + z)**2):
            _check_the_sum(f, 1, m, z, values, range(0, 4))


def test_the_sum_of_two_poles_at_zero_of_its_denominator() -> None:
    # the case z = -1 of the sum by Karr's algorithm was zoo
    z = Symbol('z')
    m = Symbol('n')
    _check_the_sum(1/((k + z)*(k + z + 2)), 0, m, z, [Integer(i) for i in range(-4, 3)], range(0, 4))


def test_a_sum_of_terms_with_cases_of_their_own() -> None:
    # z**k*(k + 1)*binomial(n, k) from 2 was nan at z = 0: the sum of two Piecewise with 1/z in their first branches,
    # without a case for z = 0; with k**2 it was nan at z = -1 too, from every lower end
    z = Symbol('z')
    for m in (n, Symbol('n', integer=True), Symbol('n')):
        for p in (k + 1, 2*k - 1, k**2 + k + 1, k**2 - k):
            for low in (0, 2, 3):
                _check_the_sum(z**k*p*binomial(m, k), low, m, z, [Integer(0), Integer(-1), Integer(1), half], range(0, 5))
        _check_the_sum(z**k*(k**2 + k + 1), 2, m, z, [Integer(0), Integer(-1), Integer(1), half], range(1, 5))


def test_the_empty_sum_is_not_under_the_closed_form() -> None:
    # RisingFactorial(z + 1, n)/gamma(n + 1) is undefined at z = 0, n = -1
    z = Symbol('z')
    m = Symbol('n', integer=True)
    _check_the_sum(binomial(m, k)*binomial(z, k), 0, m, z, [Integer(0), Integer(1), Integer(2), half], range(-1, 4))


def test_no_conditions_for_a_nonnegative_limit() -> None:
    # (n >= 2) | ((n < 2) & (Eq(n, 0) | (Abs(z) <= 1)) & ...), where n is 0 or 1
    z = Symbol('z')
    total = summation(z**k*binomial(n, k), (k, 2, n))
    assert isinstance(total, Piecewise) and not total.has(abs_(z)) and total.args[-1].cond is true
    assert not total.args[-1].expr.has(Sum)


def test_numerical_value_of_a_closed_form_which_is_zero() -> None:
    # -2*hyper((-3, -3/2), (-1/2,), -1)/3, exactly 0, had no numerical value
    z = Symbol('z')
    total = summation(binomial(n, k)/(k + z), (k, 0, n)).subs(n, 3).subs(z, Rational(-3, 2))
    assert abs(_value(as_expr(total))) < 1e-30



def _karr_sum(f: Expr, low: int, high: int) -> Expr:
    """The sum of ``f`` from ``low`` to ``high`` term by term, by Karr's
    convention for ``high < low - 1``."""
    if high >= low - 1:
        return add(*[as_expr(f.subs(k, j)) for j in range(low, high + 1)])
    return -add(*[as_expr(f.subs(k, j)) for j in range(high + 1, low)])


def test_telescoping_series_with_a_parameter_converges_where_the_shifted_term_vanishes() -> None:
    # x**2/2 for every x: the term -x**(k + 1)/(k + 1) at k = oo was taken by substitution, which is 0, and the
    # sum diverges where |x| > 1
    x = Symbol('x')
    total = summation(x**k/k - x**(k + 1)/(k + 1), (k, 2, oo))
    for value in (Integer(2), Integer(-3), 2 + I):
        assert as_expr(total.subs(x, value)).has(Sum, NaN, ComplexInfinity), value
    for value in (half, -third, I/2, Integer(1)):
        assert abs(_value(as_expr(total.subs(x, value))) - _value(value**2/2)) < 1e-30, value
    # the limit at the end is still taken where it is known
    assert summation(1/(k + 3) - 1/(k + 4), (k, 0, oo)) == third


def test_telescoping_series_with_a_parameter_has_the_telescoped_value_where_it_converges() -> None:
    # the hypergeometric series -x**2*(2*x - 3)*hyper((1, 2, 3*x/(x - 1) - 4/(x - 1)), ...)/6 under a long
    # condition: the telescoped value x**2/2 is taken where the term x**(k + 1)/(k + 1) tends to 0
    from sympy_extras.core import Le
    from sympy_extras.functions import Abs
    from sympy_extras.functions.elementary.piecewise import Piecewise
    x = Symbol('x')
    f = x**k/k - x**(k + 1)/(k + 1)
    total = summation(f, (k, 2, oo))
    assert total == Piecewise((x**2/2, Le(Abs(x), 1)), (Sum(f, (k, 2, oo)), True))
    assert as_expr(total.subs(x, half)) == Rational(1, 8)
    assert as_expr(total.subs(x, Integer(-1))) == half
    assert as_expr(total.subs(x, Integer(2))).has(Sum)
    # x**k - x**(k + 1) tends to 0 for |x| < 1 only
    g = x**k - x**(k + 1)
    assert summation(g, (k, 2, oo)) == Piecewise((x**2, Abs(x) < 1), (Sum(g, (k, 2, oo)), True))


def test_binomial_coefficients_of_the_index_are_summed_as_polynomials() -> None:
    # (n + 1)*gamma(n + 1)/(6*gamma(n - 1)) was undefined at every n <= -4; the closed form of the sum of
    # binomial(k, 3)*x**k had the factor binomial(n, 3)/(n*(n - 1)*(n - 2)), nan at n = 2, where the sum is 0
    x = Symbol('x')
    m = Symbol('n', integer=True)
    for f, low, values in ((binomial(k, 2), 0, [Integer(1)]), (binomial(k, 2), 1, [Integer(1)]),
                           (binomial(k, 3)*x**k, 0, [third, Integer(2), Integer(-1)]),
                           (binomial(k, 3)*x**k, -1, [third, Integer(2)])):
        total = summation(f, (k, low, m))
        for value in values:
            for top in range(-6, 6):
                at = as_expr(total.subs({x: value, m: Integer(top)}))
                expected = _karr_sum(as_expr(f.subs(x, value)), low, top)
                assert abs(_value(at) - _value(expected)) < 1e-30, (f, low, value, top, at)


def test_series_of_powers_over_factorials_of_a_shifted_index_at_a_zero_base() -> None:
    # x*x**(-a - 1)*(1 - uppergamma(a + 1, x)/gamma(a + 1))*exp(x) was nan at x = 0, where the series from 1 is 0
    x, a = Symbol('x'), Symbol('a')
    for low in (1, 2):
        total = summation(x**k/factorial(k + a), (k, low, oo))
        for value in (half, Integer(1), Integer(2)):
            assert as_expr(total.subs({x: Integer(0), a: value})) == 0
        assert abs(_value(as_expr(total.subs({x: third, a: half})))
                   - mpmath.nsum(lambda j: mpmath.mpf(1)/3**j/mpmath.gamma(j + mpmath.mpf(3)/2), [low, mpmath.inf])) < 1e-25


def test_lerch_phi_at_a_zero_shift_is_infinite() -> None:
    # (n + 1)*lerchphi(x, 1, n + 1) was 0 at n = -1: the sum of x**k*rf(0, k)/k! from -2 to n was 1 at n = -1, where
    # its two terms are 0
    from sympy_extras.functions import lerchphi

    x = Symbol('x')
    m = Symbol('n', integer=True)
    assert isinstance(lerchphi(x, 1, 0), ComplexInfinity)
    assert isinstance(lerchphi(x, 2, 0), ComplexInfinity)
    total = summation(x**k*rf(0, k)/factorial(k), (k, -2, m))
    assert as_expr(total.subs({x: third, m: Integer(-1)})) == 0
    assert as_expr(total.subs({x: third, m: Integer(0)})) == 1


def test_series_with_an_incomplete_gamma_function_at_its_pole() -> None:
    # 0*lowergamma(0, x) was 0: the sum of x**k/factorial(k + 1) from -2 to n was exp(x)/x at n = -2, where its only
    # term x**(-2)/factorial(-1) is 0; lowergamma(0, x) stays unevaluated (it is 0 at x = 0), the point is a case
    x = Symbol('x')
    m = Symbol('n', integer=True)
    for f in (x**k/factorial(k + 1), (k**2 + 2)*x**k/factorial(k + 1)):
        total = summation(f, (k, -2, m))
        assert as_expr(total.subs(m, -2)) == 0, f
        for top in (-1, 0, 2):
            at = as_expr(total.subs({m: top, x: third}))
            if not at.has(Sum):
                assert abs(_value(at) - _value(_karr_sum(as_expr(f.subs(x, third)), -2, top))) < 1e-30, (f, top)


def test_series_in_the_square_of_a_symbol_is_even() -> None:
    # x**(2 - 2*a)*(a - 1)*exp(x**2)*lowergamma(a - 1, x**2) (SymPy's hyperexpand too): the power was on the sheet
    # of polar_lift(x)**2, the incomplete gamma function on the principal one; of the wrong sign at x = -1, a = 1/2
    x, a = Symbol('x'), Symbol('a')
    for low in (0, 2):
        total = summation(x**(2*k)/rf(a, k), (k, low, oo))
        for xv, av in ((Integer(-1), half), (Rational(-3, 4), Rational(-2, 3)), (Integer(-2), Rational(5, 2)),
                       (Integer(1), half)):
            expected = mpmath.nsum(lambda j: _value(xv)**(2*j)/mpmath.rf(_value(av), j), [low, mpmath.inf])
            assert abs(_value(as_expr(total.subs({x: xv, a: av}))) - expected) < 1e-20, (low, xv, av)
        # and its case at x = 0, where the power (x**2)**(-a - 1) is undefined
        assert as_expr(total.subs({x: Integer(0), a: Integer(2)})) == (1 if low == 0 else 0)


def test_terminating_series_from_a_positive_lower_limit() -> None:
    # 2*x: the series was shifted to start at 0 with the index still positive, and binomial(2, k + 2)/binomial(2, k + 1)
    # was simplified to 0 for k >= 1, so only the first term was kept; the sum from 1 is 2*x + x**2
    from math import comb
    x = Symbol('x')
    assert (summation(x**k*binomial(2, k), (k, 1, oo)) - 2*x - x**2).expand() == 0
    for m in range(1, 5):
        for low in range(1, 4):
            total = summation(x**k*binomial(m, k), (k, low, oo))
            assert as_expr(total.subs(x, 2)) == sum(2**j*comb(m, j) for j in range(low, m + 1)), (m, low)


def test_hypergeometric_series_whose_generic_first_term_is_zero() -> None:
    # 0: the first term was taken from the summand simplified for a generic k, and binomial(k - 1, k) is 0 for k >= 1
    # but binomial(-1, 0) = 1; so the sum of x**k*binomial(k + a, k) was 0 at x = 1, a = -1
    x, a = Symbol('x'), Symbol('a')
    assert summation(binomial(k - 1, k), (k, 0, oo)) == 1
    assert as_expr(summation(x**k*binomial(k + a, k), (k, 0, oo)).subs({x: 1, a: -1}).doit()) == 1


def test_series_with_an_inverse_hyperbolic_tangent_at_its_singular_point() -> None:
    # 4*x*(3/(2*x) + (3*x - 3)*atanh(sqrt(x))/(2*x**(3/2)))/3 for |x| <= 1 was nan at x = 1, where the series converges
    x = Symbol('x')
    for low, expected in ((1, Integer(2)), (2, Rational(2, 3))):
        total = summation(x**k/(k**2 - quarter), (k, low, oo))
        assert as_expr(total.subs(x, 1)) == expected
        assert abs(_value(as_expr(total.subs(x, -1)))
                   - mpmath.nsum(lambda j: (-1)**j/(j**2 - mpmath.mpf(1)/4), [low, mpmath.inf])) < 1e-25
