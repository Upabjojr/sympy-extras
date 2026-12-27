"""Regression test of the open bugs of group C (2026-12) on apart:
sympy/sympy#11795, floats as the rational numbers they store, checked
numerically."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Float, I, Integer, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.polys.partfrac import apart

x = Symbol('x')


def test_sympy_11795_apart_with_floats() -> None:
    # CoercionFailed: RR was not ported
    e = (Float('0.5')*x + 1)/(x**2 + Float('3.0')*x + Float('2.0'))
    found = apart(e, x)
    assert found == Float('0.5')/(x + Float('1.0'))
    # a denominator of degree 6 with floats, two factors over the rationals
    numerator = Float('0.25')*x**3 - Float('1.5')*x + Float('2.0')
    denominator = (x**2 + Float('0.5')*x + Float('3.0'))*(x - Float('0.75'))**2*(x**2 + Float('1.0'))
    g = numerator/denominator.expand()
    split = apart(g, x)
    assert split.has(Float) and len(split.args) >= 3
    for v in (Rational(3, 10), Rational(-5, 2), Rational(17, 10) + 2*I/5, Integer(11)):
        a, b = numeric_value(g.subs(x, v), 80), numeric_value(split.subs(x, v), 80)
        assert a is not None and b is not None
        assert abs(a - b) < mpmath.mpf(10)**-12*abs(a)


def test_sympy_11795_the_rational_function_of_the_issue() -> None:
    # degree 14 over degree 14, the denominator irreducible over the
    # rationals of its floats: the polynomial part and the proper fraction
    c = [Float(s) for s in ('4.1609826642376610641e-28', '-3.7794523874503297816e-24', '5.6743825539523504126e-21',
                            '-3.3490280333667534845e-18', '1.0310151365350495889e-15', '-1.9038640942835345932e-13',
                            '2.2849515765300153532e-11', '-1.8710255961089454423e-9', '1.0753202054485226852e-7',
                            '-4.393280849251123483e-6', '0.00012734070715233181928', '-0.0025674439819028619519',
                            '0.034346984175671474437', '-0.27495604296300041325', '0.99999999999998168132')]
    d = [Float(s) for s in ('2.2710680218891296266e-14', '1.8921838854022448175e-13', '1.2922802705792779525e-11',
                            '2.2472030400428528176e-10', '4.836180087864828391e-9', '8.0163997982357503177e-8',
                            '1.1820291576355771705e-6', '0.000014908234724800242013', '0.00016019211440612189201',
                            '0.0014405527154587316474', '0.010574049161691155552', '0.060968185127283594515',
                            '0.25939094125018014036', '0.7250439570348866658', '1.0')]
    numerator: Expr = Integer(0)
    denominator: Expr = Integer(0)
    for j in range(15):
        numerator = numerator + c[j]*x**(14 - j)
        denominator = denominator + d[j]*x**(14 - j)
    f = numerator/denominator
    found = apart(f, x)
    for v in (Rational(3, 10), Rational(-5, 2), Rational(17, 10) + 2*I/5, Integer(11)):
        a, b = numeric_value(f.subs(x, v), 80), numeric_value(found.subs(x, v), 80)
        assert a is not None and b is not None
        assert abs(a - b) < mpmath.mpf(10)**-12*abs(a)
