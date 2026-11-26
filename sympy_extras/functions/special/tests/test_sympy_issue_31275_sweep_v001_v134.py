"""Regression tests for the findings V96-V111 of sympy/sympy#31275 in the
special functions, each value checked against mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import EulerGamma, I, Rational, Symbol
from sympy_extras.core.evalf import to_complex, to_float
from sympy_extras.core.expr import Expr
from sympy_extras.core.order import Order
from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.functions import assoc_legendre, expint, fresnelc, fresnels, im, log, re, zeta
from sympy_extras.functions.special.zeta_functions import Zeta

x, z = Symbol('x'), Symbol('z')
m, n = Symbol('m'), Symbol('n')


def test_series_of_the_generalized_exponential_integral() -> None:
    # sympy/sympy#31275 V96
    # SymPy: z**3*(log(z)/6 - 11/36 + EulerGamma/6 - I*pi/6), with an imaginary term which
    # DLMF 8.19.8 does not have: the remainder was not O(z**6)
    series = expint(4, z).series(z)
    polynomial = (Rational(1, 3) - z/2 + z**2/2 + z**3*(log(z)/6 - Rational(11, 36) + EulerGamma/6)
                  - z**4/24 + z**5/240)
    assert series.removeO() == polynomial
    assert series.getO() == Order(z**6)
    for point in (Rational(1, 10), Rational(1, 20)):
        remainder = to_float(polynomial.subs(z, point).evalf(30)) - float(mpmath.expint(4, float(point)))
        # the next term is -z**6/2160
        assert abs(remainder/float(point)**6 - 1/2160) < 1e-4


def _at(e: Expr, point: Expr) -> complex:
    return to_complex(e.subs(z, point).evalf(30))


def test_real_part_and_rewrites_of_the_fresnel_integrals() -> None:
    # sympy/sympy#31275 V99
    # SymPy's test calls verify_numerically eight times without asserting the results
    for point in (Rational(3, 5) + I*Rational(2, 7), Rational(-5, 4) + I/3, Rational(7, 3)):
        w = to_complex(point)
        for function, reference in ((fresnels, mpmath.fresnels), (fresnelc, mpmath.fresnelc)):
            expected = complex(reference(w))
            f = function(z)
            real, imaginary = f.as_real_imag()
            assert abs(_at(f, point) - expected) < 1e-13
            assert abs(_at(re(f), point) - expected.real) < 1e-13
            assert abs(_at(im(f), point) - expected.imag) < 1e-13
            assert abs(_at(real, point) - expected.real) < 1e-13
            assert abs(_at(imaginary, point) - expected.imag) < 1e-13
            for target in ('hyper', 'meijerg'):
                rewritten = f.rewrite(target)
                assert rewritten != f
                assert abs(_at(rewritten, point) - expected) < 1e-12, (function, target, point)


def test_sum_of_the_associated_legendre_function_has_the_condon_shortley_phase() -> None:
    # sympy/sympy#31275 V109
    # SymPy: the Sum without the factor (-1)**n, so that the rewrite was -P_1^1 for n = 1
    for target in ('Sum', 'polynomial'):
        rewritten = assoc_legendre(m, n, x).rewrite(target)
        assert rewritten.has(Sum)
        for degree in (1, 2, 3, 4):
            for order in range(degree + 1):
                value = rewritten.subs({m: degree, n: order}).doit()
                assert (value - assoc_legendre(degree, order, x)).expand() == 0, (degree, order)
                expected = float(mpmath.legenp(degree, order, 0.3))
                assert abs(to_float(value.subs(x, Rational(3, 10)).evalf()) - expected) < 1e-12*max(1, abs(expected))
    # P_1^1(x) = -sqrt(1 - x**2)
    assert float(mpmath.legenp(1, 1, 0.3)) < 0


def test_zeta_of_an_even_multiple_of_a_symbol_is_not_evaluated() -> None:
    # sympy/sympy#31275 V111
    # SymPy's test compares zeta(2*n) with itself: the sign of 2*n is not known, the node stays
    value = zeta(2*n)
    assert isinstance(value, Zeta) and value.args == (2*n,)
    assert value == Zeta(2*n)
    assert zeta(2) != Zeta(2) and abs(to_float(zeta(2).evalf()) - float(mpmath.zeta(2))) < 1e-14
