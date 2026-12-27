"""Regression tests of the open bugs of group A on the limits under assumptions."""
from sympy_extras.core import Integer, Rational, Symbol, nan, oo
from sympy_extras.core.expr import Expr
from sympy_extras.core.relational import eq
from sympy_extras.functions import Piecewise


def test_limit_depending_on_the_sign_of_c_minus_1_sympy_5172() -> None:
    # limit(expr, n, oo) raised UnknownSignError ("Not sure of sign of c - 1"); under r > 0 the cases are
    # (2**c + r - 1)/(r + 1)**c for c > 1, nan at c = 1 (0/0 at every n) and 1 for c < 1 (checked with mpmath
    # at n = 10**12: c = 3, r = 2 gives 1/3; c = 5/2, r = 1/2 gives 1.87135727246...)
    from sympy_extras.assumptions.limits import limit
    c, n, r = Symbol('c'), Symbol('n'), Symbol('r')
    expr = ((2*n*(n - r + 1)/(n + r*(n - r + 1)))**c + (r - 1)*(n*(n - r + 2)/(n + r*(n - r + 1)))**c
            - n)/(n**c - n)
    result = limit(expr, n, oo, assumptions=r > 0)
    assert isinstance(result, Piecewise)
    def at(cv: Expr, rv: Expr) -> Expr:
        value = result.subs({c: cv, r: rv})
        assert isinstance(value, Expr)
        return value
    assert at(Integer(3), Integer(2)) == Rational(1, 3)
    assert at(Integer(1), Integer(2)) is nan
    assert at(Rational(1, 2), Integer(3)) == 1
    assert abs(float(at(Rational(5, 2), Rational(1, 2))) - 1.8713572724680638) < 1e-12
    assert eq(c, 1) in [pair.cond for pair in result.args]
    # with r = 2
    assert limit(expr.subs(r, 2), n, oo).subs(c, 3) == Rational(1, 3)
