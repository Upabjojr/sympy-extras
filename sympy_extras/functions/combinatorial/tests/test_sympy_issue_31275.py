"""Regression tests for the findings of sympy/sympy#31275 in the
combinatorial functions which the ports shared with SymPy (V72, V74): the
rewrites which hold for the nonnegative integers only."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.relational import ge
from sympy_extras.functions import Binomial, Factorial, FallingFactorial, Piecewise, RisingFactorial, catalan, ff, rf
from sympy_extras.functions.combinatorial.numbers import Catalan

x = Symbol('x')
k = Symbol('k', integer=True)
m = Symbol('m', integer=True, nonnegative=True)
neg = Symbol('j', integer=True, negative=True)


def test_factorial_power_as_binomial_is_guarded() -> None:
    # V72: factorial(k)*binomial(x + k - 1, k) is zoo*0 = nan at k = -2, where rf(x, -2) = 1/((x - 1)*(x - 2))
    for node, bare in ((RisingFactorial(x, k), Factorial(k)), (FallingFactorial(x, k), Factorial(k))):
        rewritten = node.rewrite(Binomial)
        assert isinstance(rewritten, Piecewise) and rewritten.args[0].cond == ge(k, Integer(0)), rewritten
        assert rewritten.args[1].expr == node and rewritten.args[0].expr.has(bare)
    point = Rational(1, 3)
    for f, reference in ((rf, mpmath.rf), (ff, mpmath.ff)):
        for order in (-3, -2, 0, 1, 4):
            value = f(x, k).rewrite(Binomial).subs(k, Integer(order)).subs(x, point).doit()
            assert abs(complex(value.evalf(20)) - complex(reference(mpmath.mpf(1)/3, order))) < 1e-12, (f, order)
    # the bare formula where it holds, the node where it does not
    assert not isinstance(RisingFactorial(x, m).rewrite(Binomial), Piecewise)
    assert RisingFactorial(x, m).rewrite(Binomial) != RisingFactorial(x, m)
    assert RisingFactorial(x, neg).rewrite(Binomial) == RisingFactorial(x, neg)
    assert FallingFactorial(x, neg).rewrite(Binomial) == FallingFactorial(x, neg)


def test_catalan_as_factorial_is_guarded() -> None:
    # V74: factorial(2*n)/(factorial(n + 1)*factorial(n)) is nan at n = -1, -2, where catalan is -1/2, 0
    for target in (Factorial, Binomial):
        rewritten = Catalan(k).rewrite(target)
        assert isinstance(rewritten, Piecewise) and rewritten.args[0].cond == ge(k, Integer(0)), rewritten
        values = [rewritten.subs(k, Integer(order)).doit() for order in (-3, -2, -1, 0, 1, 2, 5)]
        assert values == [catalan(Integer(order)) for order in (-3, -2, -1, 0, 1, 2, 5)], target
        assert values == [0, 0, Rational(-1, 2), 1, 1, 2, 42]
        assert not isinstance(Catalan(m).rewrite(target), Piecewise) and Catalan(m).rewrite(target) != Catalan(m)
        # an order which is not an integer: the formula holds
        assert not isinstance(Catalan(x).rewrite(target), Piecewise)


def test_factorial_powers_as_gamma_functions_for_an_order_which_is_not_an_integer() -> None:
    # sympy/sympy#31275 V230: the reflected forms (-1)**k*gamma(1 - x)/gamma(1 - x - k) and
    # (-1)**k*gamma(k - x)/gamma(-x) are rf(x, k), ff(x, k) at the integers k only; SymPy gives them
    # for every k where x <= 0 (rf(-33/10, 1/2) = -2.596..., its form is not real there)
    from sympy_extras.functions import gamma
    from sympy_extras.functions.special.gamma_functions import Gamma
    y = Symbol('y')
    assert RisingFactorial(x, y).rewrite(Gamma) == gamma(x + y)/gamma(x)
    assert FallingFactorial(x, y).rewrite(Gamma) == gamma(x + 1)/gamma(x - y + 1)
    assert RisingFactorial(neg, y).rewrite(Gamma, piecewise=False) == gamma(neg + y)/gamma(neg)
    assert FallingFactorial(neg, y).rewrite(Gamma, piecewise=False) == gamma(neg + 1)/gamma(neg - y + 1)
    at = {x: Rational(-33, 10), y: Rational(1, 2)}
    for node, reference in ((RisingFactorial(x, y), mpmath.rf), (FallingFactorial(x, y), mpmath.ff)):
        value = complex(node.rewrite(Gamma).subs(at).evalf(20))
        assert abs(value - complex(reference(mpmath.mpf(-33)/10, mpmath.mpf(1)/2))) < 1e-12, node
    reflected = mpmath.mpc(-1)**0.5*mpmath.gamma(4.3)/mpmath.gamma(3.8)
    assert abs(reflected - mpmath.rf(-3.3, 0.5)) > 1
    # at the integers both branches stay, and both are right
    for node, reference in ((RisingFactorial(x, k), mpmath.rf), (FallingFactorial(x, k), mpmath.ff)):
        rewritten = node.rewrite(Gamma)
        assert isinstance(rewritten, Piecewise), node
        for point in (Rational(-33, 10), Rational(7, 3)):
            for order in (-2, 0, 3):
                value = complex(rewritten.subs(x, point).subs(k, Integer(order)).evalf(20))
                expected = complex(reference(mpmath.mpf(point.p)/point.q, order))
                assert abs(value - expected) < 1e-12*max(1.0, abs(expected)), (node, point, order)
