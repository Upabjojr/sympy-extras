"""What the Rust port of ``integrals`` refused as not ported, against the
Python: integrands with floats, numeric definite integrals, constants
recognised from floats, contour integrals with large exponents and
partial fractions over more than two square roots."""
from __future__ import annotations

from typing import Callable

import pytest

from sympy_extras.core import Expr, Float, Integer, Symbol, Tuple, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import false, true
from sympy_extras.functions import exp, log
from sympy_extras.integrals import contours
from sympy_extras.integrals._ellipticfractions import constant_field
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.heurisch import heurisch_antiderivative, heurisch_cases
from sympy_extras.integrals.recognize import recognize_constant
from sympy_extras.integrals.risch.risch import risch_integrate

from ..conftest import load
from ..numeric_agreement import assert_close

rc = load("sympy_extras_rs.core")

x, s, r = Symbol('x'), Symbol('s'), Symbol('r')
A, B, C = Symbol('A'), Symbol('B'), Symbol('C')
NONE = Symbol('NONE')


def floats(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('floats', [Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


@pytest.mark.parametrize('f', [Float(0.5)*x, exp(Float(0.5)*x), Float(1.5)*log(x), x*exp(Float(2.0)*x) + Float(0.25),
                               1/(x + Float(0.5))])
def test_risch_with_floats(f: Expr) -> None:
    assert_close(lambda: floats('risch_integrate', f, x), lambda: risch_integrate(f, x))


@pytest.mark.parametrize('f, a, b', [(exp(-x**2), Integer(0), oo), (1/(1 + x**4), Integer(0), Integer(1)),
                                     (log(x)/(1 + x), Integer(0), Integer(1))])
def test_numeric_definite_integral(f: Expr, a: Expr, b: Expr) -> None:
    """The value as a float: the port raised for the option ``numeric``."""
    assert_close(lambda: rc.logic_call('definite', [Symbol('integral'), f, x, a, b, Tuple(), Tuple(Symbol('numeric'))]),
                 lambda: definite_integral(f, (x, a, b), numeric=True), 1e-12)


@pytest.mark.parametrize('value', [(pi/4).evalf(30), (pi**2/6).evalf(30), (log(2) + 1).evalf(30), Float(0.75),
                                   Float('0.1234567890123456789012345', 25)])
def test_recognize_a_float(value: Expr) -> None:
    def python() -> Basic:
        found = recognize_constant(value)
        return NONE if found is None else found
    assert str(floats('recognize', Symbol('constant'), value, Integer(30))) == str(python())


@pytest.mark.parametrize('f', [1/(1 + x**40), x**6/(1 + x**100), 1/(1 + x**(10**20)),
                               x**(3*10**19)/(1 + x**(10**20))])
def test_sector_with_large_exponents(f: Expr) -> None:
    """The exponents of the port were machine integers."""
    def python() -> Basic:
        found = contours.sector_integral(f, x, None)
        return NONE if found is None else Tuple(found.value, found.condition)
    assert str(rc.logic_call('residues', [Symbol('sector_integral'), f, x, Integer(0), oo, Tuple(), Symbol('full')])) \
        == str(python())


def _agree(rust: Callable[[], Basic], python: Callable[[], Basic]) -> None:
    assert str(rust()) == str(python())


@pytest.mark.parametrize('e', [1/(A + B + C), A*B*C/(A - B), (A + B)*(A - B) + C**2])
def test_three_square_roots(e: Expr) -> None:
    """The field of the constants with three square roots adjoined: the
    port refused more than two."""
    squares: dict[Symbol, Expr] = {A: r**2 + 1, B: r**2 + 2, C: r**2 + 3}
    exprs: list[Expr] = [1/((s - A)*(s - B)*(s - C))]
    given: list[Basic] = [Tuple(*exprs), Tuple(s), Tuple(*[Tuple(u, v) for u, v in squares.items()]), Tuple()]
    _agree(lambda: rc.logic_call('ellipticfractions', [Symbol('normal'), *given, e]),
           lambda: constant_field(exprs, [s], squares).normal(e))


def test_roots_of_numbers_are_not_large() -> None:
    assert_close(lambda: rc.logic_call('residues', [Symbol('sector_integral'), 1/(1 + x**3), x, Integer(0), oo,
                                                    Tuple(), Symbol('full')]).args[0], lambda: 2*sqrt(3)*pi/9)


@pytest.mark.parametrize('f', [Float(0.5)*x*exp(x), exp(Float(2.0)*x), Float(0.25)*x])
def test_heurisch_refuses_floats(f: Expr) -> None:
    """The method is exact: ``None`` in the Python, no value in the port."""
    assert heurisch_antiderivative(f, x) is None and heurisch_cases(f, x) is None
    assert floats('heurisch', Symbol('antiderivative'), f, x, Tuple(), Integer(0), Integer(2)) == NONE
    assert floats('heurisch', Symbol('cases'), f, x) == NONE


@pytest.mark.parametrize('Q', [1/((s - A)*(s - B)*(s - C)), (s + A*B)/((s - C)**2*(s + r)), 1/(A*s - B*C)])
def test_partial_fractions_over_three_square_roots(Q: Expr) -> None:
    squares: dict[Symbol, Expr] = {A: r**2 + 1, B: r**2 + 2, C: r**2 + 3}
    exprs: list[Expr] = [Q, A, B, C]
    given: list[Basic] = [Tuple(*exprs), Tuple(s), Tuple(*[Tuple(u, v) for u, v in squares.items()]), Tuple()]
    candidates: list[Expr] = [A, B, C, -r, B*C/A]

    def python() -> Basic:
        field = constant_field(exprs, [s], squares)
        field.add_candidates(candidates)
        parts = field.partial_fractions(Q)
        failed = true if field.failed else false
        if parts is None:
            return Tuple(NONE, failed)
        polynomial = Tuple(*[Tuple(Integer(j), v) for j, v in sorted(parts.polynomial.items())])
        poles = Tuple(*[Tuple(alpha, beta, Tuple(*[Tuple(Integer(k), v) for k, v in sorted(powers.items())]))
                        for alpha, beta, powers in parts.poles])
        return Tuple(polynomial, poles, failed)
    _agree(lambda: rc.logic_call('ellipticfractions', [Symbol('partial_fractions'), *given, Tuple(*candidates), Q]),
           python)
