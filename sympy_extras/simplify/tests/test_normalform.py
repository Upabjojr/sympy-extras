"""The normal form modulo the relations of sines, cosines and radicals:
known identities reduce to zero, and the result has the value of the
input at sample points (evaluated by SymPy)."""
from __future__ import annotations

import random

import pytest
import sympy

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, cosh, cot, csc, exp, sec, sin, sinh, sqrt, tan, tanh
from sympy_extras.interop import sympy_expr, to_sympy
from sympy_extras.simplify.normalform import normal_form

x, y = Symbol('x'), Symbol('y')


def test_identities_reduce_to_zero() -> None:
    identities: list[Expr] = [
        sin(x)**2 + cos(x)**2 - 1,
        sin(x)**4 - cos(x)**4 - sin(x)**2 + cos(x)**2,
        1 + tan(x)**2 - sec(x)**2,
        1 + cot(x)**2 - csc(x)**2,
        tan(x) + cot(x) - sec(x)*csc(x),
        (1 - cos(x))/sin(x) - sin(x)/(1 + cos(x)),
        cosh(x)**2 - sinh(x)**2 - 1,
        1 - tanh(x)**2 - 1/cosh(x)**2,
        sin(x)**2*cos(y)**2 - cos(x)**2*sin(y)**2 - sin(x)**2 + sin(y)**2,
        sqrt(x)*sqrt(x) - x,
        1/(sqrt(x) + 1) - (sqrt(x) - 1)/(x - 1),
        x**Rational(3, 2) - x*sqrt(x),
        x**Rational(1, 3)*x**Rational(2, 3) - x,
        sqrt(x/y)*sqrt(x/y) - x/y,
        sqrt(1 - sin(x)**2)**2 - cos(x)**2,
        (1 + I)**4 + 4,
        exp(x)*exp(-x) - 1,
        exp(2*x) - exp(x)**2,
        (exp(x) + exp(-x))**2 - (exp(x) - exp(-x))**2 - 4,
        exp(x/2)*exp(x/3) - exp(5*x/6),
        cosh(x) + sinh(x) - exp(x),
        cosh(2*x) - (exp(2*x) + exp(-2*x))/2,
        tanh(x) - (exp(2*x) - 1)/(exp(2*x) + 1),
        exp(x)*(cosh(x) - sinh(x)) - 1,
        (exp(3*y) - 1)/(exp(y) - 1) - exp(2*y) - exp(y) - 1,
        1/(x + I) - (x - I)/(x**2 + 1),
        (sqrt(2) + sqrt(3))**2 - 5 - 2*sqrt(2)*sqrt(3),
        sqrt(x + sqrt(y))**4 - x**2 - 2*x*sqrt(y) - y,
    ]
    for identity in identities:
        assert normal_form(identity) == 0, identity


def test_exponential_under_a_root_is_restored() -> None:
    # the placeholder of exp(x) stayed in the result (_E under the square root) when the root was restored after it
    result = normal_form(sqrt(1 + exp(2*x))*exp(x))
    assert all(isinstance(s, type(x)) and s.name == 'x' for s in result.free_symbols)
    assert normal_form(result**2 - (1 + exp(2*x))*exp(2*x)) == 0


def test_exponentials_of_sums_with_a_content_or_a_sign() -> None:
    # exp(x + 1), exp(-x - 1) and exp(2*x + 2) were three unrelated kernels: their product or the
    # difference exp(2*x + 2) - exp(x + 1)**2 was not reduced (the Christoffel symbols of a metric
    # with exp(-x*z - 2/3) kept exp(-x*z - 2/3)*exp(x*z + 2/3), the covariant derivative of the metric
    # was not zero)
    assert normal_form(exp(x + 1)*exp(-x - 1)) == 1
    assert normal_form(exp(-x*y - Rational(2, 3))*exp(x*y + Rational(2, 3))) == 1
    assert normal_form(exp(2*x + 2) - exp(x + 1)**2) == 0
    assert normal_form(exp(x/2 + y/3)*exp(-3*x - 2*y)) == exp(-5*x/2 - 5*y/3)
    assert normal_form(exp(2*x + 2)) == exp(2*x + 2) and normal_form(exp(-x - 1)) == exp(-x - 1)
    assert normal_form(exp(x + 1)*exp(-x)) != 1 and normal_form(exp(x + 1) - exp(x + 2)) != 0


def test_exponentials_with_different_constant_terms() -> None:
    # the bug: exp(x + 1) and exp(x) were unrelated kernels, exp(x + 1) - E*exp(x)
    # was not reduced to zero; the constant terms of the exponents are split off
    # (exp(x + 1) = E*exp(x), an identity) where the exponents of one exp(w)
    # have different ones
    from sympy_extras.core import E
    assert normal_form(exp(x + 1) - E*exp(x)) == 0
    assert normal_form(exp(x + 1)/exp(x)) == E
    assert normal_form(exp(x + y + 2) - exp(2)*exp(x + y)) == 0
    assert normal_form(exp(x + sqrt(2)) - exp(sqrt(2))*exp(x)) == 0
    assert normal_form(exp(x/2 + 1)**2 - E**2*exp(x)) == 0
    assert normal_form(sinh(x + 1) - E*(exp(x) - exp(-x - 2))/2) == 0
    # the values are unchanged, and exp(x + 1) alone stays one kernel
    for e in [exp(2*x + 1)/exp(x) + exp(x + 3), exp(x) + exp(x + 1), (exp(x + 1) + 1)/(exp(x) - 2)]:
        found = normal_form(e)
        for v in [Rational(1, 3), Integer(-2)]:
            assert abs(complex((found - e).subs(x, v).evalf(30))) < 1e-25, (e, found)
    assert normal_form(exp(x + 1)) == exp(x + 1) and normal_form(exp(x + 1)*exp(-x - 1)) == 1


def test_non_identities_are_not_zero() -> None:
    for expression in [sin(x)**2 - cos(x)**2, sin(x) - cos(x), sqrt(x) - x, sin(x)**2 + cos(y)**2 - 1, cosh(x)**2 + sinh(x)**2 - 1,
                       sqrt(x) + sqrt(y), exp(x) - 1, tan(x) - sin(x), exp(2*x) - exp(x), exp(x) - exp(y)]:
        assert normal_form(expression) != 0


def test_values_are_kept() -> None:
    rnd = random.Random(61)
    atoms: list[Expr] = [x, y, sin(x), cos(x), tan(x), sqrt(x), sqrt(x + 1), cos(y), sinh(y), cosh(y), Integer(2),
                         Rational(1, 3), x**Rational(3, 2), 1/sqrt(y + 2), exp(x)]

    def build(depth: int) -> Expr:
        if depth == 0:
            return rnd.choice(atoms)
        kind = rnd.randint(0, 3)
        left, right = build(depth - 1), build(depth - 1)
        if kind == 0:
            return left + right
        if kind == 1:
            return left*right
        if kind == 2:
            return left - right**2
        return left/(right + 3)

    sx, sy = sympy.Symbol('x'), sympy.Symbol('y')
    # one of these raised KeyError: exp(2*x) when the result was converted between the forms in sines and in
    # cosines through an expression: the core turns exp(x)**2 into the new kernel exp(2*x)
    for _ in range(40):
        expression = build(3)
        reduced = normal_form(expression)
        point: dict[sympy.Basic | complex, sympy.Expr | complex] = {sx: sympy.Rational(7, 10), sy: sympy.Rational(13, 10)}
        before = sympy.N(sympy_expr(to_sympy(expression)).subs(point), 30)
        after = sympy.N(sympy_expr(to_sympy(reduced)).subs(point), 30)
        assert abs(before - after) < sympy.Float('1e-20')*(1 + abs(before))
        # a normal form: applying it again changes nothing, and the difference with the input reduces to zero
        assert normal_form(reduced - expression) == 0


def test_forms() -> None:
    assert normal_form(tan(x)*cos(x)) == sin(x)
    # the shorter of the forms in sines and in cosines
    assert normal_form(cos(x)**2) == cos(x)**2 and normal_form(1 - sin(x)**2) == cos(x)**2
    assert normal_form(1 - cos(x)**2) == sin(x)**2 and normal_form(1 + tan(x)**2) == 1/cos(x)**2
    # as many terms in both forms: the one with fewer kernels
    assert normal_form((2 + cos(x))**2) == cos(x)**2 + 4*cos(x) + 4 and normal_form((2 + sin(x))**2) == sin(x)**2 + 4*sin(x) + 4
    assert normal_form((1 - cos(x)**2)/sin(x)) == sin(x)
    assert normal_form(sqrt(x)**3) == x*sqrt(x)
    assert normal_form(Integer(6)/4) == Rational(3, 2) and normal_form(x - x) == 0
    # the fractional powers of one base become powers of one root
    assert normal_form(x**Rational(1, 2)*x**Rational(1, 3)*x**Rational(1, 6)) == x
    with pytest.raises(ZeroDivisionError):
        normal_form(1/(sin(x)**2 + cos(x)**2 - 1))


def test_logarithms_of_positive_quantities() -> None:
    from sympy_extras.functions import log
    p, q = Symbol('p', positive=True), Symbol('q', positive=True)
    two, three = log(Integer(2)), log(Integer(3))
    identities: list[Expr] = [
        log(Integer(6)) - two - three,
        log(Rational(8, 9)) - 3*two + 2*three,
        log(Integer(12))/log(Integer(2)) - 2 - three/two,
        log(p*q) - log(p) - log(q),
        log(p**3/sqrt(q)) - 3*log(p) + log(q)/2,
        log(2*p) - two - log(p),
        (log(Integer(4)) + log(p**2))**2 - 4*(two + log(p))**2,
    ]
    for identity in identities:
        assert normal_form(identity) == 0, identity
    assert normal_form(log(Integer(8))/log(Integer(2))) == 3
    # nothing is assumed about a symbol of unknown sign: log(x*y) is not log(x) + log(y) for negative x and y
    assert normal_form(log(x*y) - log(x) - log(y)) != 0 and normal_form(log(x**2) - 2*log(x)) != 0
    assert normal_form(log(2*x) - log(Integer(2)) - log(x)) != 0
    assert normal_form(log(Integer(2)) - log(Integer(3))) != 0
