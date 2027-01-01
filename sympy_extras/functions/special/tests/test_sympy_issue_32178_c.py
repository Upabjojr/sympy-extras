"""Regression tests of the items of sympy/sympy#32178 (group C) in the
numerical values of ``meijerg`` and the series of ``hyper``: the values are
compared with sums of residues computed here with mpmath's gamma
function, the series with the defining series of the function."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.order import Order
from sympy_extras.functions import exp_polar, hyper, log, meijerg
from sympy_extras.functions.combinatorial.factorials import factorial, rf

R = Rational
x = Symbol('x')


def _value(e: ExprLike) -> complex:
    return complex(to_expr(e).evalf(25))


def _close(found: complex, want: complex, tolerance: float = 1e-12) -> bool:
    return abs(found - want) <= tolerance*max(1.0, abs(want))


def test_hg6_meijerg_with_p_equal_q_outside_the_unit_circle() -> None:
    # sympy/sympy#32178 HG6: mpmath's default series for p = q, |z| > 1 and m + n != p is the series at 0
    # continued on its principal branch: these two functions, with n = 0 (the loop around the poles of
    # Gamma(1 - a_j + s) has none: the function is 0 for |z| > 1), were 0.00236 and 0.00517 + 0.00696*I
    assert _value(meijerg([], [-R(4, 3), -R(1, 3)], [R(1, 2)], [R(2, 3)], R(5, 2))) == 0
    assert _value(meijerg([], [-R(6, 5), R(7, 5), -R(13, 7)], [-R(5, 3)], [R(3, 2), R(6, 7)], R(5, 2))) == 0
    # n = 1: the sum of the residues at the poles s = a_1 - 1 - k of Gamma(1 - a_1 + s), a_1 = 1/3; it was 0.344
    with working_digits(30):
        q = mpmath.mpf
        total = mpmath.mpf(0)
        for k in range(200):
            s = q(1)/3 - 1 - k
            total += ((-1)**k/mpmath.factorial(k)*mpmath.gamma(-s)*mpmath.rgamma(1 - q(1)/5 + s)
                      * mpmath.rgamma(1 - q(2)/7 + s)*mpmath.rgamma(q(1)/2 - s)*mpmath.rgamma(q(3)/4 - s)
                      * mpmath.power(q(5)/2, s))
        want = complex(total)
    found = _value(meijerg([R(1, 3)], [R(1, 2), R(3, 4)], [0], [R(1, 5), R(2, 7)], R(5, 2)))
    assert _close(found, want)
    # delta = 1, beyond the sector of the Mellin-Barnes integral: log(1 + z) continued once around z = -1
    # (it was log(3), the principal branch of the series at 0)
    assert _close(_value(meijerg([1, 1], [], [1], [0], 2*exp_polar(2*I*pi))), _value(log(3) + 2*pi*I))
    # real parameters: the values at the conjugate arguments are conjugate
    up = _value(meijerg([R(1, 3)], [], [R(1, 4)], [], 2*exp_polar(I*pi)))
    down = _value(meijerg([R(1, 3)], [], [R(1, 4)], [], 2*exp_polar(-I*pi)))
    assert _close(up, down.conjugate())


def test_hh4_series_of_an_argument_with_a_logarithm() -> None:
    # sympy/sympy#32178 HH4: hyper((1,), (2,), x*log(x)).series(x, 0, 2) raised PoleError here (nan in SymPy);
    # the argument is put into the defining series term by term
    cases: list[tuple[list[ExprLike], list[ExprLike]]] = [([1], [2]), ([R(1, 2)], [R(3, 2), 2]), ([1, 1], [2])]
    for ap, bq in cases:
        found = hyper(ap, bq, x*log(x)).series(x, 0, 3)
        want = sum((rf_product(ap, k)/rf_product(bq, k)*(x*log(x))**k/factorial(Integer(k)) for k in range(3)),
                   Integer(0)) + Order(x**3, x)
        # (the remainder is of the order of (x*log(x))**3, as in SymPy's series of x**x; since the merges of the
        # series round the Order term says so instead of O(x**3))
        assert (found - want).expand() == Order(x**3*log(x)**3, x), (ap, bq)
    # the cases which were right: fractional powers in the argument
    assert hyper([1], [2], x**R(1, 2)).series(x, 0, 2) == \
        1 + x**R(1, 2)/2 + x/6 + x**R(3, 2)/24 + Order(x**2, x)


def rf_product(parameters: list[ExprLike], k: int) -> Expr:
    result: Expr = Integer(1)
    for p in parameters:
        result = result*rf(to_expr(p), Integer(k))
    return result
