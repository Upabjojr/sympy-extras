"""Regression tests of the defects of ``simplify``, ``nsimplify``,
``logcombine`` and ``gammasimp`` listed in sympy/sympy#32180 (group C:
items SI1-SI17) which the port shared, and guards for those it did not.
The expected values are the decimal values of the floats, the inputs
themselves, or checked with mpmath."""
from __future__ import annotations

from fractions import Fraction

import mpmath

from sympy_extras.core import Derivative, Float, I, Rational, Symbol, oo
from sympy_extras.core.function import Subs
from sympy_extras.core.limits import Limit
from sympy_extras.core.numbers import zoo
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import Sin, cos, exp, gamma, log, max_, min_, piecewise, sign, sin, tan
from sympy_extras.integrals.integral import Integral
from sympy_extras.simplify.gammasimp import combsimp, gammasimp
from sympy_extras.simplify.simplify import logcombine, nsimplify, simplify

x = Symbol('x')
A, B = Symbol('A', commutative=False), Symbol('B', commutative=False)


def test_SI7_nsimplify_keeps_the_digits_of_a_precise_float() -> None:
    # sympy/sympy#32180 SI7: 1, x, 1/3 and 61728394506173/50000000000000
    f = Float('1.00000000000000000001', 30)
    want = Rational(100000000000000000001, 10**20)
    assert nsimplify(f, rational=True) == want
    assert nsimplify(f) == want
    assert nsimplify(f*x) == want*x
    assert nsimplify(Float('0.33333333333333333333', 30), rational=True) == Rational(33333333333333333333, 10**20)
    assert nsimplify(Float('1.23456789012345678901', 30), rational=True) == Rational(123456789012345678901, 10**20)
    for text in ('1.00000000000000000001', '0.33333333333333333333', '1.23456789012345678901'):
        found = nsimplify(Float(text, 30), rational=True)
        assert isinstance(found, Rational) and found.as_fraction() == Fraction(text)


def test_SI7_nsimplify_still_identifies_precise_floats() -> None:
    # a float which is 1/3 or sqrt(2) to all its digits is still recognised
    assert nsimplify(Float('0.333333333333333333333333333333', 30)) == Rational(1, 3)
    root = nsimplify(Float('1.41421356237309504880168872420969807856967', 40))
    assert root**2 == 2 and root.is_positive
    assert nsimplify(Float(0.333333333333333)) == Rational(1, 3)
    assert nsimplify(Float('0.33333', 5)) == Rational(1, 3)
    assert nsimplify(Float(1.0000000001)) == Rational(10000000001, 10000000000)


def test_SI8_nsimplify_keeps_an_infinite_part() -> None:
    # sympy/sympy#32180 SI8: zoo (here ValueError) for oo*I, 1 + oo*I, oo + I
    for e in (oo*I, 1 + oo*I, oo + I, -oo*I + 2):
        assert nsimplify(e) == e
    assert nsimplify(oo) == oo and nsimplify(-oo) == -oo
    assert nsimplify(Float(0.5) + oo*I) == Rational(1, 2) + oo*I


def test_SI13_logcombine_with_a_zoo_coefficient() -> None:
    # sympy/sympy#32180 SI13: KeyError zoo (-zoo is zoo)
    p = Symbol('p', positive=True)
    y = Symbol('y')
    assert logcombine(zoo*log(p)) == zoo*log(p)
    assert simplify(log(p)/sign(y)) == log(p)/sign(y)
    # the opposite coefficients are still paired
    q = Symbol('q', positive=True)
    assert logcombine(log(p) - log(q)) == log(p/q)
    assert logcombine(2*log(p) - 2*log(q)) == log(p**2/q**2)


def test_SI17_simplify_without_doit_keeps_derivatives() -> None:
    # sympy/sympy#32180 SI17: 2*x*A + B; here the commutative case too
    d = Derivative(x**2, x)
    assert simplify(A*d + B, doit=False) == A*d + B
    assert simplify(x*d + 1, doit=False) == x*d + 1
    assert simplify(d, doit=False) == d
    assert simplify(exp(d), doit=False) == exp(d)
    s = Subs(x**2 + x, x, 2)
    assert simplify(A*s + 1, doit=False).has(Subs)
    kept = simplify(x*s, doit=False)
    assert kept.has(Subs) and kept.doit() == 6*x
    # the argument of the derivative is simplified apart
    found = simplify(x*Derivative(sin(x)**2 + cos(x)**2, x) + x, doit=False)
    assert found.has(Derivative) and not found.has(Sin)
    assert found.doit() == x
    # with doit the derivatives are evaluated, also in the pieces of a
    # Piecewise, which are simplified without doit
    assert simplify(A*d + B) == 2*x*A + B
    assert simplify(x*s) == 6*x
    pw = piecewise((d, x > 0), (0, True))
    assert simplify(pw) == piecewise((2*x, x > 0), (0, True))
    assert simplify(pw, doit=False) == pw
    # integrals and limits stay as before
    i = Integral(x, x, 0, 1)
    assert simplify(A*i + B, doit=False) == A*i + B
    lim = Limit(sin(x)/x, x, 0)
    assert simplify(lim + 1, doit=False) == lim + 1


def test_SI17_a_derivative_in_a_sum_keeps_its_bound_variable() -> None:
    # a derivative with the index of an enclosing sum is not hidden from it
    k, n = Symbol('k', integer=True, positive=True), Symbol('n', integer=True, positive=True)
    e = Sum(k*Derivative(x**2, x), (k, 1, n))
    found = simplify(e, doit=False)
    for value in (1, 2, 3):
        assert (found.subs(n, value).doit() - e.subs(n, value).doit()).expand() == 0


def test_SI1_piecewise_with_the_sign_of_a_periodic_function() -> None:
    # sympy/sympy#32180 SI1 (not shared): the Piecewise stays
    p, q = Symbol('p', positive=True), Symbol('q', negative=True)
    for e in (piecewise((1, sign(sin(p)) <= 0), (2, True)), piecewise((1, sign(cos(q)) >= 0), (2, True)),
              piecewise((1, sign(tan(p) - 1) > 0), (2, True))):
        assert simplify(e) == e
    assert mpmath.sin(4) < 0 and mpmath.cos(-1) > 0 and mpmath.tan(0.5) < 1


def test_SI6_piecewise_with_a_cube_root() -> None:
    # sympy/sympy#32180 SI6 (not shared): the Piecewise was turned into 3 by SymPy
    r = Symbol('x', real=True)
    e = piecewise((1, r**Rational(1, 3) > -1), (3, True))
    found = simplify(e)
    for value in (8, 0, Rational(1, 2)):
        assert found.subs(r, value) == 1


def test_SI14_gamma_inside_min_and_max() -> None:
    # sympy/sympy#32180 SI14 (not shared): ValueError in SymPy
    g = gamma(Rational(1, 3))
    assert gammasimp(min_(x, g)) == min_(x, g)
    assert combsimp(max_(x, g)) == max_(x, g)
    assert simplify(2**min_(-x, gamma(-Rational(1, 3)))) == 2**min_(-x, gamma(-Rational(1, 3)))
    found = simplify(gamma(x + 1)/gamma(x) + min_(x, g))
    gv = mpmath.gamma(mpmath.mpf(1)/3)
    for num, den in ((1, 2), (7, 3), (-3, 7)):
        value = Rational(num, den)
        t = mpmath.mpf(num)/den
        want = mpmath.gamma(t + 1)/mpmath.gamma(t) + min(t, gv)
        assert abs(complex(found.subs(x, value).evalf(30)) - complex(want)) < 1e-12
