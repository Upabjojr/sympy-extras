"""Regression tests of the known bugs of issue #77 and of the lists
reported to SymPy (sympy/sympy#31275, #30844, #30900)."""
from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest

from sympy_extras.core import Derivative, Expr, Float, Function, I, Integer, Rational, Subs, Symbol, oo, order, sqrt, srepr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import betainc, cos, cot, exp, jacobi, log, sin, tan
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.decompositions import inertia, is_hermitian, ldl
from sympy_extras.matrices.domainmatrix import DomainMatrix
from sympy_extras.polys.domains import QQ
from sympy_extras.printing.latex import latex

x, y, z, a, n = (Symbol(s) for s in 'x y z a n'.split())
f, h = Function('f'), Function('h')


def test_hermitian_with_hidden_zeros() -> None:
    hidden = ExprMatrix.from_rows([[1, cos(x)**2 + sin(x)**2 - 1], [0, 1]])
    double = ExprMatrix.from_rows([[2, sin(2*x)], [2*sin(x)*cos(x), 2]])
    assert is_hermitian(hidden) and is_hermitian(double)
    assert not is_hermitian(ExprMatrix.from_rows([[1, sin(x)], [cos(x), 1]]))
    assert not is_hermitian(ExprMatrix.from_rows([[1, I*sin(x)], [I*sin(x), 1]]))
    assert inertia(ExprMatrix.from_rows([[1, 0], [cos(x)**2 + sin(x)**2 - 1, 1]])) == (2, 0, 0)
    L, D = ldl(double)
    product = L*D*L.transpose()
    for i in range(2):
        for j in range(2):
            value = numeric_value(product[i, j].subs(x, Rational(3, 7)) - double[i, j].subs(x, Rational(3, 7)), 64)
            assert value is not None and abs(value) < 1e-12


def test_mixed_derivatives_commute() -> None:
    assert f(z, y).diff(y, z) == f(z, y).diff(z, y)
    assert f(z, y).diff(y, z) - f(z, y).diff(z, y) == 0
    assert f(x, y).diff(y, x, y) == Derivative(f(x, y), x, (y, 2)) == Derivative(f(x, y), y, x, y).doit()
    assert f(x, y).diff((y, n), x) == f(x, y).diff(x, (y, n)) == Derivative(f(x, y), x, (y, n))
    # the constructor keeps the order given, as SymPy's
    assert str(Derivative(f(x, y), y, x)) == 'Derivative(f(x, y), y, x)'


def test_derivative_with_respect_to_a_function() -> None:
    assert (a*h(x)).diff(h(x)) == a
    assert (h(x)**3).diff(h(x), 2) == 6*h(x)
    assert (h(x)**3).diff((h(x), 2)) == 6*h(x)
    assert (h(x).diff(x)**2/2 - cos(h(x))).diff(h(x)) == sin(h(x))
    assert (x*h(x) + h(y)).diff(h(x), x) == 1
    assert f(h(x)).diff(h(x)).subs(h(x), y).doit() == f(y).diff(y)
    with pytest.raises(NotImplementedError):
        Integral(h(x)**2, x, 0, 1).diff(h(x))


def test_order_of_an_unbounded_oscillation() -> None:
    for e in (1/sin(x), tan(x), x/sin(x), cot(x), 1/(1 + sin(x))):
        assert order(e, (x, oo)) != order(1, (x, oo)) and order(e, (x, oo)) != order(x, (x, oo)), e
    # bounded ones are simplified as before
    assert order(sin(x), (x, oo)) == order(1, (x, oo)) == order(1/(2 + sin(x)), (x, oo)) == order(exp(sin(x)), (x, oo))
    assert order(x*cos(x), (x, oo)) == order(x, (x, oo))
    assert str(order(1/sin(x))) == 'O(1/x)'


def test_substitution_in_an_indefinite_integral() -> None:
    integral = Integral(cos(x + y), x)
    assert isinstance(integral.subs(y, x), Subs)
    assert integral.subs(y, x).doit() == sin(2*x)
    assert Integral(h(y)*x, x).subs(h(y), x).doit() == x**3/2
    assert integral.subs(y, a) == Integral(cos(x + a), x)
    # without a closed form it stays a substitution
    assert Integral(exp(x**x + y), x).subs(y, x).doit() != Integral(exp(x**x + x), x)


def _residual(F: Expr, e: Expr, at: dict[Symbol, Expr]) -> mpmath.mpf:
    difference = F.diff(x) - e
    for s, v in at.items():
        difference = difference.subs(s, v)
    value = numeric_value(difference, 64)
    assert value is not None
    return abs(value)


def test_antiderivatives_for_negative_x() -> None:
    for e in (sqrt(1/x)*log(x), x**a*log(x) + log(1/x)/x):
        F = indefinite_integral(e, x)
        for point in (Rational(-7, 3), Rational(-1, 5), Rational(9, 4)):
            for value in (Integer(1), Rational(1, 3)):
                assert _residual(F, e, {a: value, x: point}) < 1e-12, (e, point, value)


def test_printed_forms() -> None:
    assert srepr(Function('f', nargs=2)(x, y)) == "Function('f', nargs=2)(Symbol('x'), Symbol('y'))"
    assert srepr(Function('f', nargs=(1, 2), real=True)(x)) == "Function('f', nargs=(1, 2), real=True)(Symbol('x'))"
    half = DomainMatrix([[Fraction(1, 2)]], QQ)
    assert repr(half) == 'DomainMatrix([[Fraction(1, 2)]], QQ)'
    assert eval(repr(half)) == half
    for e in (jacobi(n, Float(1.5), Float(2.5), x), betainc(a, y, Float(0.25), Float(0.5))):
        text = latex(e, decimal_separator='comma')
        assert ',' not in text.replace('{,}', ''), text
    assert '1.5,2.5' in latex(jacobi(n, Float(1.5), Float(2.5), x))
