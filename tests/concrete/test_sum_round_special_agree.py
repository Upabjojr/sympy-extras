"""The hypergeometric closed forms of the summation round (task SD) and the
known bugs of batch 28 in the Rust port against the Python, on the inputs of
the regression tests of Python (``concrete/tests/test_sum_round_SD.py``,
``integrals/tests/test_known_bugs_28.py``,
``integrals/tests/test_elliptickernels_native.py``)."""
from __future__ import annotations

from itertools import product
from typing import Any, Callable, Optional, Sequence

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.gosper import consecutive_ratio
from sympy_extras.concrete.presentation import combinatorial_form
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Catalan, Expr, I, Integer, Rational, Symbol, Tuple, false, oo, pi, sqrt, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import and_
from sympy_extras.core.relational import ge, gt
from sympy_extras.functions import (Heaviside, asinh, atan, besselj, binomial, cos, elliptic_e, elliptic_k, exp_polar,
                                    factorial, floor, gamma, im, log, re, rf, sin)
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.hyper import Hyper, hyper, meijerg
from sympy_extras.integrals.antiderivative import _on_the_real_line, antiderivative_integral, quick_shape
from sympy_extras.integrals.definite import _asymptotic_frequency, definite_integral, verify_numerically
from sympy_extras.integrals.elliptickernels import beta_weight_integral
from sympy_extras.integrals.meijerint import _principal_arguments, meijerint_definite
from sympy_extras.simplify.hyperexpand import _single_series_at_one, hyperexpand
from sympy_extras.simplify.hypersum import special_constants

from ..conftest import load

rc = load("sympy_extras_rs.core")
R = Rational
NONE = Symbol('NONE')
ZERO, ONE, TWO = Integer(0), Integer(1), Integer(2)
half = R(1, 2)
k, i, j = (Symbol(name, integer=True) for name in 'kij')
n, m, p = (Symbol(name, integer=True, nonnegative=True) for name in 'nmp')
q = Symbol('q', integer=True, positive=True)
x, z = Symbol('x'), Symbol('z')
a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
u, v = Symbol('u', positive=True), Symbol('v', real=True)

Limits = tuple[Symbol, Expr, Expr]


def outcome(f: Callable[[], object]) -> object:
    """The result, or the name of the exception."""
    try:
        return f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def same(rust: Callable[[], object], python: Callable[[], object], *what: object) -> object:
    found, expected = outcome(rust), outcome(python)
    assert found == expected, (what, found, expected)
    return expected


def op(call: str, name: str, *args: Basic) -> Any:
    return rc.logic_call(call, [Symbol(name), *args])


def rust_hyperexpand(e: Expr) -> Any:
    return rc.logic_call('hyperexpand', [e, false, Symbol('default'), NONE])


# ---------------------------------------------------------------------
# the sums

SUMS: list[tuple[Expr, Limits]] = [
    # factorials and binomials
    (binomial(n, k)**2, (k, ZERO, n)),
    ((-1)**k*binomial(2*n, k)**3, (k, ZERO, 2*n)),
    (k*binomial(n, k)**2, (k, ZERO, n)),
    (k**2*binomial(n, k)**2, (k, ZERO, n)),
    (binomial(n, k)*binomial(2*n, n - k), (k, ZERO, n)),
    (binomial(m, k)*binomial(n, k), (k, ZERO, n)),
    (binomial(i, k)**2, (k, ZERO, i)),
    # Vandermonde's identity for every m, and where both ends are 0
    (binomial(n, k)*binomial(m, n - k), (k, ZERO, n)),
    (binomial(n, k)*binomial(i, n - k), (k, ZERO, n)),
    (binomial(m, k)*binomial(p, n - k), (k, ZERO, n)),
    # terminating series
    ((-1)**k*binomial(n, k)*binomial(n + k, k), (k, ZERO, n)),
    (binomial(n, k)**2/binomial(2*n, 2*k), (k, ZERO, n)),
    (binomial(n, k)**3, (k, ZERO, n)),
    # hypergeometric values at points other than 1
    (1/(k**2*binomial(2*k, k)), (k, ONE, oo)),
    ((-1)**k/(k**2*binomial(2*k, k)), (k, ONE, oo)),
    (4**k/(k**2*binomial(2*k, k)), (k, ONE, oo)),
    (x**k/(k**2*binomial(2*k, k)), (k, ONE, oo)),
    (1/(k*binomial(2*k, k)), (k, ONE, oo)),
    (binomial(2*k, k)/(4**k*(2*k - 1)), (k, ONE, oo)),
    (k/binomial(2*k, k), (k, ONE, oo)),
    # Gauss's second theorem and Bailey's, with symbols
    (rf(a, k)*rf(b, k)/(rf((a + b + 1)/2, k)*factorial(k)*2**k), (k, ZERO, oo)),
    (rf(a, k)*rf(1 - a, k)/(rf(c, k)*factorial(k)*2**k), (k, ZERO, oo)),
    # Kummer, Dixon, Watson and Whipple
    (rf(R(1, 3), k)*rf(R(1, 5), k)*(-1)**k/(rf(R(17, 15), k)*factorial(k)), (k, ZERO, oo)),
    (rf(half, k)*rf(R(1, 3), k)*rf(R(1, 4), k)/(rf(R(7, 6), k)*rf(R(5, 4), k)*factorial(k)), (k, ZERO, oo)),
    (rf(R(1, 3), k)*rf(R(1, 5), k)*rf(R(1, 7), k)/(rf(R(23, 30), k)*rf(R(2, 7), k)*factorial(k)), (k, ZERO, oo)),
    (rf(R(1, 3), k)*rf(R(2, 3), k)*rf(R(1, 5), k)/(rf(R(6, 5), k)*rf(R(1, 5), k)*factorial(k)), (k, ZERO, oo)),
]


@pytest.mark.parametrize('f, limits', SUMS, ids=str)
def test_sums(f: Expr, limits: Limits) -> None:
    same(lambda: rc.logic_call('summation', [f, Tuple(*limits)]), lambda: summation(f, limits), f, limits)


def test_known_values_of_the_sums() -> None:
    # (the values themselves, not only the agreement)
    known: dict[int, Expr] = {
        0: binomial(2*n, n), 1: (-1)**n*factorial(3*n)/factorial(n)**3, 4: binomial(3*n, n), 5: binomial(m + n, n),
        7: binomial(m + n, n), 8: rf(i + 1, n)/factorial(n), 10: (-1)**n, 11: 4**n/binomial(2*n, n),
        12: hyper((-n, -n, -n), (1, 1), -1), 13: pi**2/18, 14: -2*asinh(half)**2, 15: pi**2/2, 17: sqrt(3)*pi/9,
        18: ONE, 19: 2*sqrt(3)*pi/27 + R(2, 3)}
    for index, value in known.items():
        f, limits = SUMS[index]
        assert rc.logic_call('summation', [f, Tuple(*limits)]) == value, f


def test_consecutive_ratios() -> None:
    for f, (index, _, _) in SUMS:
        def python() -> Basic:
            found = consecutive_ratio(f, index)
            return NONE if found is None else found
        same(lambda: op('gosper', 'ratio', f, index), python, f)


def test_vandermonde_with_both_ends_zero_at_integers() -> None:
    f = binomial(m, k)*binomial(p, n - k)
    s = rc.logic_call('summation', [f, Tuple(k, ZERO, n)])
    for vm, vp, vn in product(range(0, 3), repeat=3):
        value = s.subs({m: vm, p: vp, n: vn})
        if not value.has(Sum):
            assert value == binomial(vm + vp, vn)


# ---------------------------------------------------------------------
# factorials and binomials

FORMS: list[Expr] = [
    gamma(2*n + 1)/gamma(n + 1)**2, gamma(m + n + 1)/(gamma(m + 1)*gamma(n + 1)),
    gamma(n + half)/(sqrt(pi)*gamma(n + 1)), q**2*gamma(2*q)/gamma(q + 1)**2,
    gamma(3*n + 1)*factorial(n)/(gamma(2*n + 1)*gamma(n + 1)**2), rf(-n, n)/factorial(n), rf(-n, n)/rf(half - n, n),
    rf(m + 1, n)/factorial(n), gamma(q + 3)*gamma(q)/gamma(q + 1)**2, gamma(2*j + 1)/gamma(j + 1)**2,
    m*gamma(n + half), gamma(n + 3)*gamma(n)/gamma(n + 1)**2, gamma(half - n)*factorial(n), rf(half, n)/factorial(n),
    x*gamma(2*n + 1)/gamma(n + 1)**2 + gamma(n + 1)/gamma(n)*sin(x), factorial(n)**2/factorial(2*n + 1),
    piecewise((gamma(2*j + 1)/gamma(j + 1)**2, and_(ge(j, -1), gt(j, -half))), (ZERO, True)),
    piecewise((binomial(m, n)*gamma(m - n + 1)*gamma(m + n + 1)/gamma(m + 1)**2, gt(m - n, -1)), (ZERO, True)),
    piecewise((gamma(i + j + 1)/(gamma(i + 1)*gamma(j + 1)), and_(ge(i, 2), ge(j - i, 0))), (ONE, True))]


@pytest.mark.parametrize('e', FORMS, ids=str)
def test_combinatorial_forms(e: Expr) -> None:
    same(lambda: rc.logic_call('combinatorial_form', [e]), lambda: combinatorial_form(e), e)


# ---------------------------------------------------------------------
# hypergeometric functions

HYPERS: list[tuple[list[Expr], list[Expr], Expr]] = [
    ([-n, n + 1], [ONE], ONE), ([ONE, ONE, ONE], [R(3, 2), TWO], z), ([ONE, ONE, ONE], [R(3, 2), TWO], R(3, 4)),
    ([ONE, ONE, ONE], [R(3, 2), TWO], Integer(-3)), ([ONE, ONE, ONE], [R(3, 2), TWO], Integer(3)),
    ([ONE, ONE, ONE], [R(5, 2), TWO], R(1, 4)), ([ONE, ONE, TWO], [R(3, 2), Integer(3)], R(1, 4)),
    ([ONE, ONE, ONE], [half, TWO], R(1, 4)), ([TWO, TWO, TWO], [R(3, 2), Integer(3)], R(1, 4)),
    # the arguments on every sheet
    ([R(2, 3)], [R(5, 3)], -x**6), ([R(2, 3)], [R(5, 3)], x**6), ([R(2, 3)], [R(5, 3)], -2*x**3),
    ([R(2, 3)], [R(5, 3)], -v**2), ([R(2, 3)], [R(5, 3)], x), ([ONE, ONE], [TWO], -x**2),
    ([ONE], [a], x**2), ([], [R(1, 3)], x**4),
    # the constants at 1
    ([half, half, half], [ONE, R(3, 2)], ONE), ([ONE, half, ONE], [R(3, 2), R(3, 2)], ONE),
    ([half, half, half], [R(3, 2), R(3, 2)], ONE)]


@pytest.mark.parametrize('ap, bq, t', HYPERS, ids=str)
def test_hyperexpand(ap: list[Expr], bq: list[Expr], t: Expr) -> None:
    e = hyper(ap, bq, t)
    same(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)


def test_terminating_series_are_their_values() -> None:
    cases: list[tuple[list[Expr], list[Expr], Expr, Expr]] = [
        ([-n, -n, -n], [ONE, ONE], Integer(-1), Integer(3)), ([-n, -n, -n], [ONE, ONE], Integer(-1), Integer(60)),
        ([-n, -n, -n], [ONE, ONE], Integer(-1), half), ([-n], [Integer(3)], half, TWO),
        ([-n, -R(3, 2)], [-half], Integer(-1), Integer(3)), ([-n], [-ONE], TWO, Integer(3)),
        ([-n], [TWO], x, Integer(3))]
    for ap, bq, t, value in cases:
        e = hyper(ap, bq, t)
        same(lambda: rust_subs(e, value), lambda: e.subs(n, value), e, value)
    assert rust_subs(hyper([-n, -n, -n], [ONE, ONE], Integer(-1)), Integer(3)) == 56
    assert isinstance(rust_subs(hyper([-n], [-ONE], TWO), Integer(3)), Hyper)


def rust_subs(e: Expr, value: Expr) -> Any:
    return rc.subs(e, n, value)


def test_special_constants() -> None:
    expected = [(list(upper), list(lower), value) for upper, lower, value in special_constants()]
    assert rc.core_extra_call('special_constants') == expected


Lists = tuple[list[Expr], list[Expr], list[Expr], list[Expr]]

AT_ONE: list[Lists] = [
    ([half, half, half], [], [ZERO, half], [ZERO]), ([ONE, ONE, ONE], [], [half, half], [ZERO]),
    ([ONE, ONE, ONE], [], [ONE, ONE], [ZERO]), ([ONE, ONE], [ONE], [ONE, ONE, ONE], []),
    ([R(1, 3), R(1, 4), R(1, 5)], [], [half, R(7, 2)], [R(1, 9)]),
    ([half, -R(5, 2)], [R(8, 9)], [R(2, 3), R(3, 4), R(4, 5)], []),
    ([R(2, 3), R(3, 4), R(2, 7)], [], [R(4, 5), R(1, 3)], [R(8, 9)])]


@pytest.mark.parametrize('lists', AT_ONE, ids=str)
def test_meijerg_at_one(lists: Lists) -> None:
    an, aother, bm, bother = lists

    def python() -> Optional[Expr]:
        return _single_series_at_one(an, aother, bm, bother, True)
    same(lambda: rc.core_extra_call('single_series_at_one', an, aother, bm, bother), python, lists)
    e = meijerg(an, aother, bm, bother, ONE)
    same(lambda: rust_hyperexpand(e), lambda: hyperexpand(e), e)


# ---------------------------------------------------------------------
# the integrals

MEIJER: list[tuple[Expr, Expr, Expr]] = [
    (elliptic_k(-x**2)/(1 + x**2), ZERO, oo), (atan(x)/(x*(1 + x**2)), ZERO, oo), (cos(x**2)*besselj(0, x), ZERO, oo),
    (sin(x**2)*besselj(1, x)/x, ZERO, oo), (Heaviside(1 - 2*x)*besselj(0, x), ZERO, oo),
    (Heaviside(1 - x/2)*besselj(0, x), ZERO, oo), (cos(x)*Heaviside(1 - 2*x), ZERO, oo)]


@pytest.mark.parametrize('f, low, high', MEIJER, ids=str)
def test_meijerint(f: Expr, low: Expr, high: Expr) -> None:
    def python() -> Basic:
        found = meijerint_definite(f, x, low, high)
        return NONE if found is None else Tuple(*found)
    same(lambda: op('meijerint', 'definite', f, x, low, high), python, f)


def test_principal_arguments() -> None:
    third = R(1, 3)
    arguments: Sequence[Expr] = [
        exp_polar(I*pi)*u, exp_polar(-I*pi)*u, exp_polar(I*pi/2)*x, exp_polar(I*pi/2)*u, exp_polar(-I*pi/3)/7,
        exp_polar(3*I*pi/2)*u, exp_polar(I*pi/3)**2*u, u]
    for argument in arguments:
        e = besselj(third, argument)
        same(lambda: op('meijerint', 'principal_arguments', e), lambda: _principal_arguments(e), e)


def test_beta_weights() -> None:
    cases: list[tuple[Expr, Expr, Expr]] = [
        (elliptic_k(x)/sqrt(x), ZERO, ONE), (3*x*elliptic_e(x), ZERO, ONE), (elliptic_e(x)/sqrt(1 - x), ZERO, half),
        (elliptic_e(2*x)/sqrt(1 - x), ZERO, ONE)]
    for f, low, high in cases:
        def python() -> Basic:
            found = beta_weight_integral(f, x, low, high)
            return NONE if found is None else found
        same(lambda: op('elliptickernels', 'beta', f, x, low, high), python, f)
    assert op('elliptickernels', 'beta', cases[0][0], x, ZERO, ONE) == 4*Catalan


def test_frequencies_at_infinity() -> None:
    for argument in [sqrt(x**2 + 1), 2*sqrt(x**2 + 9), x + 1/x, x**2, log(x), sqrt(x), x*log(x), x + log(x)]:
        found = op('definite', 'frequency', argument, x)
        expected = _asymptotic_frequency(argument, x)
        if expected is None:
            assert found == NONE, argument
        else:
            assert isinstance(found, Rational) and abs(found.p/found.q - float(expected)) < 1e-12, argument


def test_oscillation_of_asymptotically_linear_arguments() -> None:
    for av, bv in ((ONE, ONE), (R(3, 2), R(1, 3)), (Integer(3), TWO)):
        f = sin(av*sqrt(x**2 + bv**2))/sqrt(x**2 + bv**2)
        for value, agrees in ((pi*besselj(0, av*bv)/2, true), (pi*besselj(0, av*bv)/3, false)):
            assert verify_numerically(value, f, x, ZERO, oo) is (agrees is true)
            assert op('definite', 'verify', value, f, x, ZERO, oo, Tuple(), TWO, Tuple()) == agrees, (f, value)
    f = sin(sqrt(x**2 + 1))/sqrt(x**2 + 1)
    same(lambda: op('definite', 'integral', f, x, ZERO, oo, Tuple(), Tuple()), lambda: definite_integral(f, (x, ZERO, oo)))


def test_half_angle_example_of_the_conventions() -> None:
    cases: list[tuple[Expr, Expr, Expr]] = [(floor(re(x)/pi) + im(x), ZERO, 2*pi), (re(x), I, ONE), (sin(x), ZERO, ONE)]
    for F, low, high in cases:
        same(lambda: op('antiderivative', 'on_the_real_line', F, x, low, high), lambda: _on_the_real_line(F, x, low, high))
    for f in [sqrt(2 + 2*sin(x)), 3*sqrt(1 - cos(2*x + 1)), sqrt(2 + sin(x))]:
        shape = op('antiderivative', 'shape', f, x)
        assert (shape.args[1] == true) is quick_shape(f, x), f
    f = sqrt(2 + 2*sin(x))
    found = antiderivative_integral(f, x, ZERO, 2*pi)
    assert found is not None and op('antiderivative', 'integral', f, x, ZERO, 2*pi) == found.value == 8
    ranges: list[tuple[Expr, Expr]] = [(ZERO, 2*pi), (ZERO, 3*pi), (-pi, R(5, 2)*pi), (R(1, 3), R(17, 3))]
    for low, high in ranges:
        same(lambda: op('definite', 'integral', f, x, low, high, Tuple(), Tuple()),
             lambda: definite_integral(f, (x, low, high)), low, high)
