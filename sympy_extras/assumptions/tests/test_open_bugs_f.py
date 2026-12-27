"""Regression tests of the open bugs of group F on the limits under assumptions."""
import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, nan, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Piecewise, exp


def _expression(n: mpmath.mpf, c: mpmath.mpf, r: mpmath.mpf) -> mpmath.mpc:
    base = n + r*(n - r + 1)
    return ((2*n*(n - r + 1)/base)**c + (r - 1)*(n*(n - r + 2)/base)**c - n)/(n**c - n)


def test_limit_with_cases_on_r_and_c_sympy_5172() -> None:
    # open bugs, group F, item 3: without an assumption on r the limit took more than 400 s and gave cases on
    # c - r with an unevaluated branch; the generic value (2/(r + 1))**c + (r - 1)*(1/(r + 1))**c of c > 1
    # needed r > 0, and the degenerate value r = -1 (the denominator n + r*(n - r + 1) of degree 0) had no case
    from sympy_extras.assumptions.limits import limit
    c, n, r = Symbol('c'), Symbol('n'), Symbol('r')
    expr = ((2*n*(n - r + 1)/(n + r*(n - r + 1)))**c + (r - 1)*(n*(n - r + 2)/(n + r*(n - r + 1)))**c
            - n)/(n**c - n)
    result = limit(expr, n, oo)
    assert isinstance(result, Piecewise)

    def at(cv: Expr, rv: Expr) -> Expr:
        value = result.subs({c: cv, r: rv})
        assert isinstance(value, Expr)
        return value
    # c > 1, r != -1, on both sides of -1: the value at n = 10**40 (mpmath)
    mpmath.mp.dps = 60
    for cv, rv in ((Rational(5, 2), Integer(-3)), (Rational(3, 2), Rational(-1, 2)), (Integer(3), Integer(2)),
                   (Rational(7, 4), Rational(-9, 2))):
        expected = _expression(mpmath.mpf(10)**40, mpmath.mpf(cv.p)/cv.q, mpmath.mpf(rv.p)/rv.q)
        found = numeric_value(at(cv, rv), 100)
        assert found is not None and abs(complex(found) - complex(expected)) < 1e-15
    assert at(Integer(3), Integer(2)) == Rational(1, 3)
    # c = 1: 0/0 at every n
    assert at(Integer(1), Integer(5)) is nan and at(Integer(1), Integer(-1)) is nan
    # c < 1: 1, except at r = -1 for c >= 1/2
    assert at(Rational(1, 2), Integer(3)) == 1 and at(Rational(1, 3), Integer(-1)) == 1
    # r = -1: the numerator grows like exp(I*pi*c)*(1 - 2**(1 - c))*n**(2*c)
    assert (at(Rational(1, 2), Integer(-1)) - 1 - (sqrt(2) - 1)*I).expand() == 0
    assert at(Rational(3, 4), Integer(-1)) == oo*exp(3*I*pi/4)
    assert at(Integer(3), Integer(-1)) == -oo
    value = _expression(mpmath.mpf(10)**12, mpmath.mpf(5)/2, mpmath.mpf(-1))
    assert abs(value) > 1e29 and abs(mpmath.arg(value) - mpmath.pi/2) < 1e-6
    value = _expression(mpmath.mpf(10)**12, mpmath.mpf(1)/2, mpmath.mpf(-1))
    assert abs(value - (1 + (mpmath.sqrt(2) - 1)*1j)) < 1e-5
