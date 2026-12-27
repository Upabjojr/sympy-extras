"""sympy/sympy#31643 (second half): the minimal polynomials of sums of
angles at a common level took minutes by composing resultants; they are
now computed in the cyclotomic field (polys.numberfields.cyclotomic)."""
from __future__ import annotations

import time

import sympy

from sympy_extras.core import I, Rational, Symbol, pi, sqrt
from sympy_extras.functions import cos, cot, csc, exp, sec, sin, tan
from sympy_extras.interop import to_sympy
from sympy_extras.polys.numberfields.cyclotomic import cyclotomic_minimal_polynomial
from sympy_extras.polys.numberfields.minpoly import minimal_polynomial
from sympy_extras.settings import settings

x = Symbol('x')


def test_issue_31643_zero_sums_are_fast() -> None:
    zeros = [1/cos(23*pi/66) + 4*sin(12*pi/66) - 4*sin(16*pi/66) + sqrt(3) - sqrt(11),
             tan(pi/66) - 4*sin(2*pi/66) + 4*sin(8*pi/66) + 4*sin(12*pi/66) - sqrt(11),
             tan(7*pi/66) + 4*sin(4*pi/66) - 4*sin(20*pi/66) + 4*sin(28*pi/66) - sqrt(3),
             tan(9*pi/70) - 4*sin(16*pi/70) + 4*sin(24*pi/70) - 4*sin(32*pi/70) + sqrt(7),
             sin(5*pi/84)/sin(20*pi/84) + 2*sin(5*pi/84) - 2*sin(15*pi/84) + 2*sin(31*pi/84) - sqrt(2)]
    start = time.perf_counter()
    for z in zeros:
        assert minimal_polynomial(z, x) == x
    # minutes each before (SymPy: 209 s to more than 1200 s)
    assert time.perf_counter() - start < 5 * settings.time_scale
    # the control of the issue: one sign flipped is not zero
    control = tan(9*pi/70) - 4*sin(16*pi/70) + 4*sin(24*pi/70) + 4*sin(32*pi/70) + sqrt(7)
    m = minimal_polynomial(control, x)
    assert m != x and abs(complex(m.subs(x, control).evalf(60))) < 1e-30


def test_issue_31643_against_sympy() -> None:
    cases = [cos(pi/7) + sqrt(3), sec(2*pi/9) - cot(pi/9) + I, sin(pi/7)*cos(pi/7) + I,
             Rational(1, 3)*csc(pi/11) - tan(2*pi/11)**2, exp(2*I*pi/9) + sqrt(-3) + sqrt(Rational(2, 5)),
             (cos(pi/9) + sqrt(2))**-2]
    for e in cases:
        found = cyclotomic_minimal_polynomial(e)
        assert found is not None
        expected = sympy.Poly(sympy.minimal_polynomial(to_sympy(e).rewrite(sympy.cos), sympy.Symbol('x')))
        assert found == [int(c) for c in expected.all_coeffs()], e


def test_issue_31643_other_shapes_fall_back() -> None:
    # no angle left, an irrational exponent of a sum, a pole: the composition decides
    assert cyclotomic_minimal_polynomial(cos(pi/5) + sqrt(3)) is None
    assert cyclotomic_minimal_polynomial((cos(pi/7) + 1)**Rational(1, 3)) is None
    root = (cos(pi/7) + 1)**Rational(1, 3)
    assert minimal_polynomial(root, x) == 8*x**9 - 28*x**6 + 28*x**3 - 7
    assert minimal_polynomial(sqrt(2) + sqrt(3), x) == x**4 - 10*x**2 + 1
