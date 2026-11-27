"""Regression tests for the findings V137 and V138 of sympy/sympy#31275 on
the native Mellin transforms: a transform which must be real, and the strip
and the condition which SymPy's test never compared."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Heaviside, gamma
from sympy_extras.integrals.mellin import mellin_kernel, mellin_transform

x, s, a, beta = Symbol('x'), Symbol('s'), Symbol('a'), Symbol('beta')
b = Symbol('b', positive=True)


def _mellin_quadrature(sign: int, bv: float, av: float, sv: float) -> float:
    """The Mellin integral of ``(sqrt(x + b**2) + sign*b)**a/sqrt(x + b**2)``
    by quadrature in ``x = exp(u)``, the difference written
    ``x/(sqrt(x + b**2) + b)`` (no cancellation for small ``x``)."""
    def integrand(u: mpmath.mpf) -> mpmath.mpf:
        t = mpmath.exp(u)
        root = mpmath.sqrt(t + bv**2)
        base = root + bv if sign > 0 else t / (root + bv)
        return mpmath.exp(u * sv) * base**av / root
    with mpmath.workdps(30):
        return float(mpmath.quad(integrand, [-mpmath.inf, -40, -10, 0, 10, 40, mpmath.inf]))


def test_mellin_transform_of_a_power_of_a_shifted_root_is_real() -> None:
    # sympy/sympy#31275 V137
    # SymPy's XFAIL expected the factor (-1)**(a + 1) in the transform of
    # (sqrt(x + b**2) - b)**a/sqrt(x + b**2), a positive integrand: at
    # b = 13/10, a = -3/5, s = 7/10 the integral is 24.11956582081...
    # (quadrature). The table did not have this integrand and no
    # transform was returned; with x = b**2*sinh(2*v)**2 it is a Beta
    # integral, 2**(a + 2*s)*b**(a + 2*s - 1)*gamma(a + s)*gamma(1 - a -
    # 2*s)/gamma(1 - s) on the strip -a < Re(s) < (1 - a)/2
    point: dict[Symbol, Expr] = {b: Rational(13, 10), a: Rational(-3, 5), s: Rational(7, 10)}
    expected = 2**(a + 2*s)*b**(a + 2*s - 1)*gamma(a + s)*gamma(1 - a - 2*s)/gamma(1 - s)
    for f in ((sqrt(x + b**2) - b)**a/sqrt(x + b**2), (sqrt(x + b**2) + (-b))**a/sqrt(x + b**2)):
        found = mellin_transform(f, x, s)
        assert found is not None
        assert found.strip == (-a, (1 - a)/2)
        value = numeric_value(found.transform.subs(point), 100)
        assert value is not None and abs(complex(value) - 24.119565820810238) < 1e-10, found
        assert abs(complex(value) - _mellin_quadrature(-1, 1.3, -0.6, 0.7)) < 1e-10
        for other in ({b: Rational(4, 5), a: Rational(-1, 2), s: Rational(3, 5)},
                      {b: Integer(2), a: Rational(1, 2), s: Rational(-3, 10)}):
            mine, theirs = numeric_value(found.transform.subs(other), 100), numeric_value(expected.subs(other), 100)
            assert mine is not None and theirs is not None and abs(complex(mine) - complex(theirs)) < 1e-12
    # at a second point of the strip, and the companion with the sum (the
    # value of SymPy's test for b > 0), on its strip 0 < Re(s) < (1 - a)/2
    found = mellin_transform((sqrt(x + b**2) - b)**a/sqrt(x + b**2), x, s)
    assert found is not None
    value = numeric_value(found.transform.subs({b: Integer(2), a: Rational(1, 2), s: Rational(-3, 10)}), 100)
    assert value is not None and abs(complex(value) - _mellin_quadrature(-1, 2.0, 0.5, -0.3)) < 1e-10
    found = mellin_transform((sqrt(x + b**2) + b)**a/sqrt(x + b**2), x, s)
    assert found is not None and found.strip == (0, (1 - a)/2)
    for bv, av, sv in ((Rational(13, 10), Rational(-3, 5), Rational(7, 10)), (Integer(1), Rational(-3, 2), Rational(6, 5))):
        value = numeric_value(found.transform.subs({b: bv, a: av, s: sv}), 100)
        quadrature = _mellin_quadrature(1, float(bv), float(av), float(sv))
        assert value is not None and abs(complex(value) - quadrature) < 1e-10*(1 + abs(quadrature))
    # a scaled argument x**2, a shift which is not the root of the constant
    # term (not in the table: nothing)
    found = mellin_transform((sqrt(3*x**2 + 4) - 2)**a/sqrt(3*x**2 + 4), x, s)
    assert found is not None
    value = numeric_value(found.transform.subs({a: Rational(-1, 5), s: Rational(9, 10)}), 100)

    def scaled(u: mpmath.mpf) -> mpmath.mpf:
        t = mpmath.exp(u)
        root = mpmath.sqrt(3*t*t + 4)
        return mpmath.exp(u*mpmath.mpf('0.9'))*(3*t*t/(root + 2))**mpmath.mpf('-0.2')/root
    quadrature = float(mpmath.quad(scaled, [-mpmath.inf, -40, -10, 0, 10, 40, mpmath.inf]))
    assert value is not None and abs(complex(value) - quadrature) < 1e-10
    assert mellin_transform((sqrt(x + 4) - 3)**a/sqrt(x + 4), x, s) is None


def test_mellin_transforms_of_the_beta_kernels_have_their_strips() -> None:
    # sympy/sympy#31275 V138
    # `assert mt[1], mt[2] == (...)` compared nothing: the strips are
    # Re(s) > 0 for (1 - x)**(beta - 1) on (0, 1) and Re(s) < 1 - beta for
    # (x - 1)**(beta - 1) on (1, oo), both under beta > 0, hence the strip
    # (0, 1 - beta) of their sum
    lower = mellin_kernel((1 - x)**(beta - 1), x, cutoff='lower')
    upper = mellin_kernel((x - 1)**(beta - 1), x, cutoff='upper')
    assert lower is not None and upper is not None
    first, second = lower.quotient(), upper.quotient()
    assert first.as_expr(s) == gamma(beta)*gamma(s)/gamma(beta + s)
    assert second.as_expr(s) == gamma(beta)*gamma(1 - beta - s)/gamma(1 - s)
    assert first.strip == (0, oo) and second.strip == (-oo, 1 - beta)
    assert first.condition == (beta > 0) and second.condition == (beta > 0)
    # at beta = 1/3, s = 1/4 (inside both strips) against the Beta integrals
    point: dict[Symbol, Expr] = {beta: Rational(1, 3), s: Rational(1, 4)}
    for quotient, expected in ((first, 6.353586485553422), (second, 4.651148117708087)):
        value = numeric_value(quotient.as_expr(s).subs(point), 100)
        assert value is not None and abs(complex(value) - expected) < 1e-12
    # the factors with the step functions written out are not in the table:
    # nothing is returned for them (never a transform with a wrong strip)
    whole = mellin_transform((1 - x)**(beta - 1)*Heaviside(1 - x) + a*(x - 1)**(beta - 1)*Heaviside(x - 1), x, s)
    if whole is not None:
        assert whole.strip == (0, 1 - beta) and whole.condition == (beta > 0)
