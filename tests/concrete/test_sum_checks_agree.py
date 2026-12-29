"""The Rust port of ``concrete/_sum_checks.py`` (the checked closed forms of
hypergeometric sums) against the Python module, compared as strings."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.concrete._sum_checks import partial_fraction_sum
from sympy_extras.concrete._sum_checks import joined_cases, with_regular_gammas, with_rising_factorials
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.karr import summation as karr_summation
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Eq, Expr, Integer, Rational, Symbol, Tuple, oo
from sympy_extras.functions import RisingFactorial, binomial, factorial, gamma
from sympy_extras.functions.elementary.piecewise import Piecewise

from ..conftest import load
from .values import has_hidden_zero, same_values

rc = load("sympy_extras_rs.core")
k = Symbol('k', integer=True)
n = Symbol('n', integer=True, nonnegative=True)
z, b = Symbol('z'), Symbol('b')
half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)

CASES: list[tuple[Expr, int, Expr]] = [
    # nan before (d1ef31fe), or log(1 - exp_polar(4*I*pi/3))
    (1/((k + half)*(k + 2)), 0, oo), (1/((k + half)*(k + 3*half)*(k + 2)), 0, oo),
    (1/((k + quarter)*(k + third)*(k + 3*half)), 0, oo),
    (gamma(k + half)*gamma(k + 1)/(gamma(k + 3*half)*gamma(k + 3)), 0, oo), (1/((k + third)*(k + 2)), 0, oo),
    (1/((k + quarter)**2*(k + 3)), 0, oo), ((-1)**k/((k + third)**2*(k + 2)), 0, oo),
    # cancelled logarithms at 1
    (1/((k + half)**2*(k + 3)), 0, oo),
    # undefined at the integers
    ((-1)**k*binomial(n, k)**2, 0, n), (k/((k + 1)**2*(k + 3)), 1, n), (1/((k + third)*(k + 2)), 0, n),
    ((-1)**k*binomial(n, k)/(k + z), 1, n),
    (binomial(n, k)*z**k*b**(n - k), 0, n),
    # empty sums (77a536ce)
    (binomial(n, k), 1, n + 1), (binomial(n, k), 1, n),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_closed_forms(i: int) -> None:
    f, low, high = CASES[i]
    e = Sum(f, (k, low, high))
    assert str(rc.logic_call('sum_doit', [e])) == str(e.doit()), e


def test_values_of_a_form_with_a_case_for_the_empty_sum() -> None:
    # (Python's expand leaves the branches of a Piecewise alone, that of the Rust core does not: known difference)
    e = Sum((-1)**k*binomial(n, k)**2, (k, 1, n))
    form = str(e.doit())
    assert form.startswith('Piecewise((0, Eq(n, 0))')
    for size in range(5):
        value = str(e.subs(n, size).doit())
        assert str(rc.logic_call('series', [Symbol('subs'), rc.logic_call('sum_doit', [e]), n, Integer(size)])) == value


def test_partial_fraction_sums() -> None:
    cases: list[tuple[Expr, int, Expr]] = [
        (1/(k + half), 0, oo), (k/(k + half), 0, oo), (1/((k - 2)*(k + half)), 0, oo), (1/(k**2 + 1), 0, oo),
        (1/((k - 2)*(k + half)), 3, n), (1/((k + 1)*(k + half)), 0, oo), (1/(k + 1)**2, 0, n), (1/(2*k + 1)**3, 0, n)]
    for f, low, high in cases:
        py = partial_fraction_sum(f, k, low, high)
        rs = str(rc.logic_call('series', [Symbol('partial_fraction_sum'), f, k, Integer(low), high]))
        assert rs == ('()' if py is None else str(py)), f


def outcome(f: Callable[[], object]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__


#: A plain symbol, an integer and a nonnegative integer as the upper end.
ENDS: list[Symbol] = [Symbol('n'), Symbol('n', integer=True), n]


def _parametric(m: Symbol) -> list[tuple[Expr, int, Expr]]:
    c = binomial(m, k)
    found: list[tuple[Expr, int, Expr]] = [
        # f4ef9dd2: a pole of a parameter, or at a number, in the range
        (1/((b + k)*(b + k + 1)), 0, m), (1/((b + k)*(b + k + 1)*(b + k + 2)), 0, m), (1/((2*b + k)*(2*b + k + 1)), 1, m),
        (gamma(b + k)/gamma(k + 1), 0, m), (c/(k + b), 0, m), (1/((b + k)*(b + k + 1)), 0, oo),
        (1/((k - 3)*(k - 2)), 0, oo), (1/((k - 3)*(k - 2)), 0, m), (1/((k - 3)*(k - 2)), 4, oo),
        ((-1)**k*c/(k + z), 0, m), (half**k/factorial(b + k), 0, m), (gamma(k + 1)/gamma(b + k), 1, m), (z**(-k), 1, m),
        # be85b4c5, be87e5fd: tails, zeros of a parameter
        (c*z**k, 0, m), (k*c*z**k, 1, m), ((-1)**k*c/(k + z)**2, 0, m), (c*z**(m - k), 0, m), (c*z**(m - k), 1, m),
        # 6e2aebb0: isolated values of the parameter
        (c*z**k/(k + 1), 0, m), (c*z**k/(k + 2), 1, m), (c*(-1)**k*z**k/(k + 1), 0, m), (c*z**k/((k + 1)*(k + 2)), 0, m),
        (c*(z - 1)**k/(k + 1), 0, m), (z**k/factorial(k + 1), 0, m), (z**(2*k), 0, m), (z**k/((k + 1)*(k + 2)), 0, m),
        (z**k/(k + 1), 0, oo), (z**k/factorial(k + 2), 0, oo), (z**k/(k + 1)**2, 1, oo), (c*z**k/(2*k + 1), 1, m),
        # 3d21dea4: empty sums
        ((-1)**k*c/(k + z), 1, m), ((-1)**k*c/binomial(k + z, k), 0, m), (1/(k + z)**2, 1, m),
        (gamma(k + z)/gamma(k + 1), 1, m), (c/(k + z)**2, 1, m), (1/((k + z)*(k + z + 2)), 0, m), (k, 1, m),
        # 454e36c8: terms with cases of their own
        (z**k*(k + 1)*c, 2, m), (z**k*(k**2 + k + 1)*c, 0, m), (z**k*(k**2 - k)*c, 3, m), (z**k*(k**2 + k + 1), 2, m),
        (c*binomial(z, k), 0, m), (z**k*c, 2, m),
        # 0093e2db: a term 0/0, a negative integer as the top
        ((-1)**k*k*c/(k + z), 0, m), ((-1)**k*binomial(z, k), 0, m)]
    return found


PARAMETRIC: list[tuple[Expr, int, Expr]] = [case for m in ENDS for case in _parametric(m)]


@pytest.mark.parametrize('i', range(len(PARAMETRIC)))
def test_sums_with_a_parameter(i: int) -> None:
    f, low, high = PARAMETRIC[i]
    e = Sum(f, (k, low, high))
    got, wanted = outcome(lambda: rc.logic_call('sum_doit', [e])), outcome(lambda: e.doit())
    # (the cases of several Piecewise merged into one are in the order of a set in the Python, and the conditions of
    # convergence of a hypergeometric series have their connectives in another order)
    if got != wanted and (has_hidden_zero(wanted) or wanted.count('Sum(') > got.count('Sum(')):
        # (or a case whose sum the Python left when its time was up)
        assert same_values(rc.logic_call('sum_doit', [e]), e.doit()), e
        return
    assert got == wanted or _cases(got) == _cases(wanted), e


def _cases(text: str) -> list[str]:
    import re
    return sorted(part.strip('()') for part in re.split(r'\), \(| [&|] |, (?=\(\()', text.replace('Piecewise((', '')))


def _without_numbers(text: str) -> str:
    import re
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', text)


KARR: list[tuple[Expr, int, Expr]] = [
    case for m in ENDS[:2] for case in [
        (binomial(m, k)*factorial(k)*z**k, 0, m), (binomial(m, k)*factorial(k)*(z - 1)**k, 0, m),
        (binomial(m, k)*factorial(k)/(z + 2)**k, 1, m), (binomial(m, k)*factorial(k)*z**k*b**(m - k), 0, m),
        (k*binomial(m, k)*factorial(k)*z**k, 0, m), (binomial(m, k)*z**(m - k), 1, m), (k*z**k*binomial(m, k), 1, m),
        ((-1)**k*binomial(m, k)/(k + z), 1, m), (binomial(m, k)*z**k/(k + 1), 0, m), (1/((k + z)*(k + z + 2)), 0, m),
        (z**k*(k + 1)*binomial(m, k), 2, m), (1/(k + z)**2, 1, m)]]


@pytest.mark.parametrize('i', range(len(KARR)))
def test_karr_with_a_parameter(i: int) -> None:
    f, low, high = KARR[i]
    for special in (True, False):
        flags = [Symbol('auto'), Symbol('special' if special else 'nospecial')]
        got = outcome(lambda: rc.logic_call('karr', [Symbol('summation'), f, k, Integer(low), high] + flags))
        wanted = outcome(lambda: karr_summation(f, (k, Integer(low), high), special_values=special))
        assert _without_numbers(got) == _without_numbers(wanted), (f, low, high, special)


def test_no_cases_when_they_are_not_asked_for() -> None:
    f = binomial(n, k)*z**k/(k + 1)
    got = rc.logic_call('summation', [f, Tuple(k, Integer(0), n), Symbol('nospecial')])
    assert str(got) == str(summation(f, (k, 0, n), special_values=False))


def test_helpers() -> None:
    m = Symbol('n')
    for e in (gamma(m + z)/gamma(m + 1)/gamma(z), gamma(m + 1)*gamma(z + 1)/(z*gamma(m + z + 1)),
              gamma(z + 1)/gamma(z), RisingFactorial(z, m), z**m*gamma(b + m)/gamma(b)):
        for name, f in (('with_rising_factorials', with_rising_factorials), ('with_regular_gammas', with_regular_gammas)):
            assert outcome(lambda: rc.logic_call('series', [Symbol(name), e, m])) == outcome(lambda: f(e, m)), (name, e)
    f = z**k*binomial(m, k)
    value = Piecewise((Integer(1), Eq(z, 0)), ((z + 1)**m, True)) + Piecewise((Integer(2), Eq(z, 0)), (z*(z + 1)**m, True))
    got = outcome(lambda: rc.logic_call('series', [Symbol('joined_cases'), value, f, k, Integer(0), m]))
    assert got == outcome(lambda: joined_cases(value, f, k, Integer(0), m))
