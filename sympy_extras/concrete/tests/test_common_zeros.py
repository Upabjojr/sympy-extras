"""Infinite sums and products with two parameters which converge, or
whose closed form is undefined, only at isolated points or on curves of
the plane of the parameters (``sympy_extras.concrete._common_zeros``):
the cases, checked against mpmath at points of those sets."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.concrete._common_zeros import common_zeros, sum_convergence_conditions
from sympy_extras.concrete.expr_with_limits import Product, Sum, product_, sum_
from sympy_extras.core import Integer, Rational, Symbol, oo
from sympy_extras.core.expr import Expr
from sympy_extras.functions.elementary.piecewise import Piecewise

k = Symbol('k', integer=True)
a, b = Symbol('a', real=True), Symbol('b', real=True)

MpFunction = Callable[[mpmath.mpf], mpmath.mpf]


def _at(found: Expr, va: Expr, vb: Expr) -> complex:
    value = found.subs({a: va, b: vb})
    assert isinstance(value, Expr) and not value.has(Sum, Product, Piecewise), (found, va, vb, value)
    z = reliable_complex(value, 25)
    assert z is not None, value
    return z


def _close(value: complex, expected: complex) -> bool:
    return abs(value - expected) <= 1e-10*max(1.0, abs(expected))


def _nsum(f: MpFunction) -> complex:
    return complex(mpmath.nsum(f, [1, mpmath.inf]))


def _nprod(f: MpFunction) -> complex:
    return complex(mpmath.exp(mpmath.nsum(lambda j: mpmath.log(f(j)), [1, mpmath.inf])))


def test_common_zeros() -> None:
    assert common_zeros([a - b], [a, b]) == [(common_zeros([a - b], [a, b])[0][0], {a: b})]
    # (the isolated common zero of two conditions, and the origin of a definite form)
    zeros = common_zeros([a, b - 1], [a, b])
    assert [rule for _, rule in zeros] == [{a: Integer(0), b: Integer(1)}]
    assert [rule for _, rule in common_zeros([a**2 + b**2], [a, b])] == [{a: Integer(0), b: Integer(0)}]
    # (a curve which is not written so gets no case: the circle)
    assert common_zeros([a**2 + b**2 - 1], [a, b]) == []
    assert common_zeros([Integer(1)], [a, b]) == []
    assert sum_convergence_conditions((a*k + b)/(k*(k + 1)), k, [a, b]) == [a]
    assert sum_convergence_conditions(1/(k*(k + a)), k, [a, b]) is None


def test_sums_converging_on_a_line() -> None:
    mpmath.mp.dps = 20
    # the bug: the sum was left unevaluated, with no case at a = 0, where it converges to b
    found = sum_((a*k + b)/(k*(k + 1)), (k, 1, oo)).doit()
    assert isinstance(found, Piecewise)
    assert _at(found, Integer(0), Rational(3, 7)) == complex(3/7)
    assert found.subs({a: Integer(1), b: Integer(1)}).has(Sum)
    # the bug: no case on the line a = b, where the sum is (pi*coth(pi) - 1)/2
    found = sum_(((a - b)*k + 1)/(k**2 + 1), (k, 1, oo)).doit()
    for v in (Rational(1, 3), Integer(-2)):
        assert _close(_at(found, v, v), _nsum(lambda j: 1/(j**2 + 1)))
    assert found.subs({a: Integer(1), b: Integer(0)}).has(Sum)


def test_sum_at_the_zero_of_a_definite_form() -> None:
    mpmath.mp.dps = 20
    # the bug: the closed form, undefined at a = b = 0 (0/0), had no case there, where the sum is pi**2/6
    found = sum_(1/(k*(k + a**2 + b**2)), (k, 1, oo)).doit()
    assert _close(_at(found, Integer(0), Integer(0)), complex(mpmath.pi**2/6))
    assert _close(_at(found, Integer(1), Integer(2)), _nsum(lambda j: 1/(j*(j + 5))))


def test_products_converging_on_curves() -> None:
    mpmath.mp.dps = 20
    # the bug: no case on the line a + b = 1, where the product converges to 1/(gamma(1 + a)*gamma(2 - a))
    found = product_((k + a)*(k + b)/(k*(k + 1)), (k, 1, oo)).doit()
    va = Rational(1, 3)
    assert _close(_at(found, va, 1 - va), _nprod(lambda j: (j + 1/mpmath.mpf(3))*(j + 2/mpmath.mpf(3))/(j*(j + 1))))
    found = product_((k + a)/(k + b), (k, 1, oo)).doit()
    assert _at(found, Rational(5, 2), Rational(5, 2)) == 1
    # the bug: at a = 0 the case was sin(pi*sqrt(-b))/(sqrt(-b)*sinh(pi)), undefined at b = 0
    found = product_((k**2 + a*k + b)/(k**2 + 1), (k, 1, oo)).doit()
    assert _close(_at(found, Integer(0), Integer(0)), complex(mpmath.pi/mpmath.sinh(mpmath.pi)))
    assert _close(_at(found, Integer(0), Integer(2)), _nprod(lambda j: (j**2 + 2)/(j**2 + 1)))
    # the bug: sinh(pi*sqrt(a**2 + b**2))/(pi*sqrt(a**2 + b**2)), undefined at a = b = 0, where it is 1
    found = product_((k**2 + a**2 + b**2)/k**2, (k, 1, oo)).doit()
    assert _close(_at(found, Integer(0), Integer(0)), 1)


def test_product_cases_are_not_nested() -> None:
    # the bug: doit evaluated the unevaluated product of the last case again and again: a Piecewise 200 deep
    found = product_((k**2 + a*k)/(k**2 + 1), (k, 1, oo)).doit()
    assert isinstance(found, Piecewise) and len(found.args) == 2
    assert isinstance(found.args[1].expr, Product)


def test_divergent_sums_with_a_vanishing_factor() -> None:
    # the bug: oo*(a + b + 3), nan at a + b = -3, where every term is 0 and so is the sum
    found = sum_((a + b + 3)/k, (k, 1, oo)).doit()
    assert found.subs({a: Integer(-4), b: Integer(1)}) == 0
    assert found.subs({a: Integer(1), b: Integer(1)}) == oo
    # the bug: -oo*a + pi**2*(a + b)/6, nan at a = 0, where the sum is pi**2*b/6
    found = sum_((-a*k + a + b)/k**2, (k, 1, oo)).doit()
    assert _close(_at(found, Integer(0), Rational(1, 3)), complex(mpmath.pi**2/18))
    # (a parameter which cannot take the value: no case)
    c = Symbol('c', positive=True)
    assert sum_(c/k, (k, 1, oo)).doit() == oo


def test_sums_with_geometric_parts_converging_on_a_set() -> None:
    from sympy_extras.core import I
    from sympy_extras.functions.elementary.exponential import exp
    mpmath.mp.dps = 20
    # the bug: oo*(a - b) with no case: at a = b every term is 0, and so is the sum
    for term in [(a - b)*2**k, (a - b)*exp(k)]:
        found = sum_(term, (k, 0, oo)).doit()
        assert _at(found, Rational(2, 3), Rational(2, 3)) == 0
    # the bug: no case on the line a = b, where the divergent part vanishes and the sum is pi**2/6
    found = sum_((a - b)*2**k + 1/k**2, (k, 1, oo)).doit()
    assert _close(_at(found, Integer(-3), Integer(-3)), complex(mpmath.pi**2/6))
    # the bug: unevaluated, with no case on the curve a*b = 1, where the sum is -log(2)
    found = sum_((a*b - 1)*3**k + (-1)**k/k, (k, 1, oo)).doit()
    assert _close(_at(found, Integer(2), Rational(1, 2)), complex(-mpmath.log(2)))
    assert found.subs({a: Integer(1), b: Integer(2)}).has(Sum)
    # (an oscillating part: it must tend to 0) the bug: unevaluated, no case at a = b
    found = sum_((a - b)*k*(-1)**k + 2**(-k), (k, 1, oo)).doit()
    assert _close(_at(found, Integer(1), Integer(1)), 1)
    found = sum_((a - b)**2*k**2*2**k + (a - 1)*3**k + 1/k**2, (k, 1, oo)).doit()
    assert _close(_at(found, Integer(1), Integer(1)), complex(mpmath.pi**2/6))
    # (no case where the sum converges for every value: |I| = 1 and the term tends to 0)
    assert sum_convergence_conditions((a - b)*I**k/k + 2**(-k), k, [a, b]) is None


def test_products_of_powers_converging_on_a_set() -> None:
    from sympy_extras.functions.elementary.exponential import exp
    mpmath.mp.dps = 20
    # the bug: (2**(a - b))**oo, with no case at a = b where every factor is 1
    found = product_(2**(a - b), (k, 1, oo)).doit()
    assert _at(found, Rational(1, 5), Rational(1, 5)) == 1
    found = product_(a*b, (k, 1, oo)).doit()
    assert _at(found, Integer(4), Rational(1, 4)) == 1
    # the bug: unevaluated, no case at a = b (the sum of (a - b)/k diverges otherwise)
    found = product_(exp((a - b)/k), (k, 1, oo)).doit()
    assert _at(found, Integer(-2), Integer(-2)) == 1
    assert found.subs({a: Integer(1), b: Integer(0)}).has(Product)
    found = product_(3**((a - b)*k), (k, 1, oo)).doit()
    assert _at(found, Integer(5), Integer(5)) == 1
