"""Regression tests for the findings V137 and V138 of sympy/sympy#31275 on
the native Mellin transforms: a transform which must be real, and the strip
and the condition which SymPy's test never compared."""
from __future__ import annotations

from sympy_extras.core import Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Heaviside, gamma
from sympy_extras.integrals.mellin import mellin_kernel, mellin_transform

x, s, a, beta = Symbol('x'), Symbol('s'), Symbol('a'), Symbol('beta')
b = Symbol('b', positive=True)


def test_mellin_transform_of_a_power_of_a_shifted_root_is_real() -> None:
    # sympy/sympy#31275 V137
    # SymPy's XFAIL expected the factor (-1)**(a + 1) in the transform of
    # (sqrt(x + b**2) - b)**a/sqrt(x + b**2), a positive integrand: at
    # b = 13/10, a = -3/5, s = 7/10 the integral is 24.11956582081...
    # (quadrature). The table does not have this integrand: no transform
    # is returned, and one which is returned must have this value
    point: dict[Symbol, Expr] = {b: Rational(13, 10), a: Rational(-3, 5), s: Rational(7, 10)}
    for f in ((sqrt(x + b**2) - b)**a/sqrt(x + b**2), (sqrt(x + b**2) + (-b))**a/sqrt(x + b**2)):
        found = mellin_transform(f, x, s)
        if found is not None:
            value = numeric_value(found.transform.subs(point), 100)
            assert value is not None and abs(complex(value) - 24.119565820810238) < 1e-10, found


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
