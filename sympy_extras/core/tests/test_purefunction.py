"""Pure functions: derivatives of functions without their variable."""

from __future__ import annotations

import pytest

from sympy_extras.core import (D, Derivative, Expr, Function, Integer, Lambda, PureFunction, Subs, Symbol, pure)
from sympy_extras.core.purefunction import _SLOT
from sympy_extras.functions import besselj, cos, exp, log, sin

f, g, h = Function('f'), Function('g'), Function('h')
x, a = Symbol('x'), Symbol('a')


def test_derivative_of_a_function_without_its_variable() -> None:
    # the request: f' instead of Lambda(x, Derivative(f(x), x))
    assert str(D(f)) == "f'"
    assert D(f) == pure(Lambda(x, Derivative(f(x), x)))
    assert D(f) == PureFunction.from_expr(Derivative(f(x), x), x)
    assert str(D(f, 2)) == "f''" and str(D(f, 3)) == "f'''" and str(D(f, 4)) == 'f^(4)'
    assert D(D(f)) == D(f, 2) and D(f, 0) == pure(f)
    with pytest.raises(ValueError):
        D(f, -1)


def test_sums_of_derivatives_and_derivatives_of_sums() -> None:
    assert str(D(f) + D(g)) == "f' + g'"
    assert str(D(f + g)) == "f' + g'"
    assert D(f + g) == D(f) + D(g)
    assert str(D(f) + g) == "f' + g"
    assert str(g + D(f)) == "f' + g"
    # unevaluated until doit, as Derivative
    assert str(D(f + g, evaluate=False)) == "(f + g)'"
    assert D(f + g, evaluate=False) != D(f + g)
    assert D(f + g, evaluate=False).doit() == D(f) + D(g)
    assert str(D(D(f) + g, evaluate=False)) == "(f' + g)'"
    assert D(D(f) + g) == D(f, 2) + D(g)


def test_values() -> None:
    assert D(f)(x) == Derivative(f(x), x)
    assert (D(f) + g)(x) == Derivative(f(x), x) + g(x)
    assert D(f, 2)(x) == Derivative(f(x), (x, 2))
    # at a number: the derivative at the point, with a bound variable
    at_two = D(f)(Integer(2))
    assert isinstance(at_two, Subs) and at_two.point == (Integer(2),)
    assert D(f + g)(x) == (f(x) + g(x)).diff(x)
    # the private variable never reaches the values at a variable
    assert _SLOT not in (D(f*g)(x)).free_symbols
    assert D(f).as_lambda(x) == Lambda(x, Derivative(f(x), x))
    # a value at a number, whose Subs binds the private variable, inside
    # another pure function
    with_value = pure(lambda t: t*D(f)(Integer(2)))
    assert with_value(x) == x*D(f)(Integer(2)) and with_value.free_symbols == set()


def test_rules_of_differentiation() -> None:
    assert str(D(f*g)) == "f*g' + f'*g"
    assert D(f/g)(x) == (f(x)/g(x)).diff(x) and str(D(f/g)) == "-f*g'/g**2 + f'/g"
    assert str(D(f @ g)) == "f'∘g*g'"
    assert D(f @ g) == (D(f) @ g)*D(g)
    assert (D(f @ g))(x) == (f(g(x))).diff(x)
    assert str(D(f @ g @ h)) == "f'∘g∘h*g'∘h*h'"
    assert D(sin) == pure(cos) and str(D(sin)) == 'cos'
    assert D(exp) == pure(exp)
    assert str(D(log)) == '1/id'
    assert str(D(a*f + 1)) == "a*f'"
    assert D(f**2) == 2*f*D(f)


def test_arithmetic_and_composition_of_functions() -> None:
    assert str(f + g) == 'f + g' and str(f - g) == 'f - g' and str(-f) == '-f'
    assert str(2*f) == '2*f' and str(f*2) == '2*f' and str(f/g) == 'f/g' and str(f**2) == 'f**2'
    assert str(1 + f) == 'f + 1' and str(a + f) == 'a + f'
    assert (f + g)(x) == f(x) + g(x)
    assert (f @ g)(x) == f(g(x)) and str(f @ g) == 'f∘g'
    assert (f @ sin)(x) == f(sin(x))
    identity = pure(lambda t: t)
    assert str(identity) == 'id' and str(f @ (2*identity + 1)) == 'f∘(2*id + 1)'
    assert str(D(f @ (2*identity + 1))) == "2*f'∘(2*id + 1)"
    assert sum([D(f), D(f, 2)], pure(0)) == D(f) + D(f, 2)
    assert (f + g).free_symbols == set() and (a*f).free_symbols == {a}


def _integral_of_f(t: Expr) -> Expr:
    assert isinstance(t, Symbol)
    return f(t).integrate(t)


def test_conversions_and_printing() -> None:
    assert str(pure(exp)) == 'exp' and str(pure(3)) == '3'
    assert str(pure(Lambda(x, x**2))) == 'id**2'
    assert str(pure(lambda t: besselj(2, t))) == 'besselj(2, ·)'
    assert str(pure(lambda t: f(t, 2))) == 'f(·, 2)'
    # no point-free form: printed as a Lambda
    assert str(pure(_integral_of_f)) == 'Lambda(x, Integral(f(x), x))'
    with pytest.raises(TypeError):
        pure(Function('k', 2))
    with pytest.raises(TypeError):
        pure(Lambda((x, a), x + a))
    assert hash(D(f + g)) == hash(D(f) + D(g))
