"""The recurrences of round 27 in the Rust port against the Python, on the
inputs of its regression tests (``solvers/tests/test_dr_RA.py``,
``test_qrecurr.py``, ``test_rsolve.py``, ``test_recurrence_systems.py`` and
``test_holonomic_sequences.py``)."""
from __future__ import annotations

import re
from fractions import Fraction
from math import comb, factorial as int_factorial
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import pytest

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Eq, Expr, Function, I, Integer, Rational, Symbol, Tuple, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.numbers import number_from_fraction
from sympy_extras.functions import KroneckerDelta, Piecewise, factorial, harmonic
from sympy_extras.polys.polytools import cancel
from sympy_extras.solvers.holonomic_sequences import (AsymptoticEstimate, FormalSolution, HolonomicFunction,
                                                      HolonomicSequence, differential_equation_to_recurrence,
                                                      find_linear_recurrence, guess_holonomic_sequence,
                                                      holonomic_function, holonomic_sequence,
                                                      recurrence_to_differential_equation)
from sympy_extras.solvers.qrecurr import rsolve_q_dalembertian, rsolve_q_hypergeometric, rsolve_q_rational
from sympy_extras.solvers.recurr import rsolve_hypergeometric, rsolve_linear, rsolve_liouvillian
from sympy_extras.solvers.recurrence_systems import rsolve_bivariate, rsolve_linear_system
from sympy_extras.solvers.rsolve import rsolve, rsolve_multiplicative, rsolve_riccati

from ..conftest import load

rc = load("sympy_extras_rs.core")
n, k, a, c, m, x = (Symbol(name) for name in 'n k a c m x'.split())
i = Symbol('k', integer=True)
f, u, y, z = (Function(name) for name in 'f u y z'.split())
X, A = Function('x'), Function('a')
ONE, ZERO = Integer(1), Integer(0)
NONE = Symbol('NONE')

#: an equation or an expression equal to zero
Equation = Union[Expr, Eq]
#: numbers given to the holonomic sequences
Numbers = Sequence[Union[int, Fraction]]


def _text(call: Callable[[], Any]) -> str:
    """The result as text (or the name of the exception), the numbers of the
    dummies left out."""
    try:
        found = call()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    if isinstance(found, (list, tuple)):
        found = Tuple(*found)
    return re.sub(r'\b_([a-zA-Z]+)_?\d*\b', r'\1', str(found))


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _text(rust)
    assert text == _text(python)
    return text


def _op(call: str, name: str, *args: Basic) -> Any:
    return rc.logic_call(call, [Symbol(name), *args])


def _pairs(init: Mapping[Expr, Expr]) -> Tuple:
    return Tuple(*[Tuple(key, value) for key, value in init.items()])


def _values(init: Mapping[Expr, Expr]) -> dict[AppliedUndef, Union[Expr, int]]:
    """The values with their keys as the Python takes them."""
    return {key: value for key, value in init.items() if isinstance(key, AppliedUndef)}


def _init(init: Mapping[Expr, Expr]) -> Union[dict[AppliedUndef, Union[Expr, int]], dict[int, Union[Expr, int]]]:
    """The values by index when the keys are integers."""
    indices: dict[int, Union[Expr, int]] = {key.p: value for key, value in init.items() if isinstance(key, Integer)}
    return indices if indices else _values(init)


# ---------------------------------------------------------------------------
# linear recurrences

def _composed(ratio: Expr, coefficients: list[Expr]) -> list[Expr]:
    """The coefficients of ``(N - ratio)`` applied to the operator."""
    d = len(coefficients) - 1
    result: list[Expr] = []
    for j in range(d + 2):
        previous = coefficients[j - 1].subs(n, n + 1) if j >= 1 else ZERO
        result.append(cancel(previous - ratio*(coefficients[j] if j <= d else ZERO)))
    return result


R1 = 2*(n + 1)*(n + 3)/((n + 5)*(n + 7))
R2 = -(n + 2)*(n + 4)/(3*(n + 6))
R3 = Rational(1, 2)*(n + 1)**2/(n + 9)

OPERATORS: list[list[Expr]] = [
    _composed(R3, _composed(R2, _composed(R1, [ONE]))),
    [n**2 + 1, -(2*n + 1), ONE],
    [-(n + 1), ZERO, ONE],
    [-n, ZERO, ONE],
    [-(n + 1)*(n + 2), ZERO, ZERO, ONE],
    [-n*(n + 1)*(n + 2), n + 2, (n - 1)*(n + 1)],
    [ONE, -(n + 1), ONE],
    [n + 1, -3*(2*n + 3), n + 2]]


@pytest.mark.parametrize('coefficients', OPERATORS, ids=str)
def test_hypergeometric_and_liouvillian_solutions(coefficients: list[Expr]) -> None:
    given = Tuple(*coefficients)
    _agree(lambda: _op('recurr', 'rsolve_hypergeometric', given, n), lambda: rsolve_hypergeometric(coefficients, n))
    _agree(lambda: _op('recurr', 'rsolve_liouvillian', given, n), lambda: rsolve_liouvillian(coefficients, n))


LINEAR: list[tuple[Expr, Optional[dict[Expr, Expr]]]] = [
    (y(n + 2) - (2*n + 1)*y(n + 1) + (n**2 + 1)*y(n), {y(0): ONE, y(1): Integer(3)}),
    (y(n + 2) - (n + 1)*y(n), None),
    (y(n + 2) - (n + 1)*y(n), {y(0): ONE, y(1): ONE}),
    (y(n + 2) - n*y(n), None),
    (y(n + 2) - n*y(n), {y(0): Integer(5), y(1): ONE}),
    (y(n + 3) - (n + 1)*(n + 2)*y(n), {y(0): ONE, y(1): Integer(2), y(2): -ONE}),
    ((n - 1)*(n + 1)*y(n + 2) + (n + 2)*y(n + 1) - n*(n + 1)*(n + 2)*y(n), None),
    (y(n + 3) - y(n + 2) - (n + 1)*y(n + 1) + (n + 1)*y(n), {y(0): ONE, y(1): ZERO, y(2): Integer(2)}),
    (y(n + 2) - a*(n + 1)*y(n), {y(0): ONE, y(1): Integer(2)}),
    (n*y(n) - 3*(2*n - 1)*y(n - 1) + (n - 1)*y(n - 2), {y(0): ONE, y(1): Integer(3)}),
    # d'Alembertian right-hand sides
    (y(n + 1) - y(n) - harmonic(n), {y(0): ONE}),
    (y(n + 1) - 2*y(n) - harmonic(n), {y(0): ZERO}),
    (y(n + 1) - y(n) - Sum(1/factorial(i), (i, 0, n)), {y(0): Integer(2)}),
    (y(n + 2) - 3*y(n + 1) + 2*y(n) - n*harmonic(n), {y(0): ONE, y(1): -ONE}),
    ((n + 1)*y(n + 1) - (n + 2)*y(n) - harmonic(n + 1), {y(0): ZERO}),
    (y(n + 1) - y(n) - harmonic(n) - 2**n, {y(0): ZERO}),
    (y(n + 1) - y(n) - Sum(2**i + 1/(i + 1), (i, 0, n - 1)), {y(0): ONE}),
    ((n + 2)*y(n + 2) - (2*n + 3)*y(n + 1) + (n + 1)*y(n) - harmonic(n, 2), {y(0): ONE, y(1): Integer(2)}),
    (y(n + 1) - a*y(n) - harmonic(n), {y(0): ONE}),
    # algebraic numbers with parameters or several of them
    (y(n + 1) - sqrt(2)*a*y(n), {y(0): ONE}),
    (y(n + 2) - (sqrt(2) + sqrt(3))*y(n + 1) + sqrt(6)*y(n), {y(0): ZERO, y(1): ONE}),
    (y(n + 1) - (I + sqrt(2))*(n + 1)*y(n), {y(0): ONE}),
    (y(n + 2) - (sqrt(2) + a)*y(n + 1) + sqrt(2)*a*y(n), {y(0): ZERO, y(1): ONE})]


@pytest.mark.parametrize('equation,init', LINEAR, ids=str)
def test_linear(equation: Expr, init: Optional[dict[Expr, Expr]]) -> None:
    given = NONE if init is None else _pairs(init)
    _agree(lambda: _op('recurr', 'rsolve_linear', equation, y(n), given),
           lambda: rsolve_linear(equation, y(n), None if init is None else _values(init)))


# ---------------------------------------------------------------------------
# q-difference and mixed recurrences

Q_OPERATORS: list[list[Expr]] = [
    [c**(2*n + 2), -c*(c + 1)*c**n, ONE],
    [c**(2*n + 1), -(c + 1)*c**n, ONE],
    [c**n, -(1 + c**n), ONE],
    [-(c**n - 1), c**(n + 31) - 1],
    [-(n + c**n), n + 1 + c**(n + 1)]]


@pytest.mark.parametrize('coefficients', Q_OPERATORS, ids=str)
def test_q_solutions(coefficients: list[Expr]) -> None:
    given = Tuple(*coefficients)

    def rational() -> Optional[Tuple]:
        found = rsolve_q_rational(coefficients, n)
        return None if found is None else Tuple(NONE if found[0] is None else found[0], Tuple(*found[1]))
    _agree(lambda: _op('qrecurr', 'rsolve_q_rational', given, n, NONE), rational)
    _agree(lambda: _op('qrecurr', 'rsolve_q_hypergeometric', given, n, NONE),
           lambda: rsolve_q_hypergeometric(coefficients, n))
    _agree(lambda: _op('qrecurr', 'rsolve_q_dalembertian', given, n, NONE),
           lambda: rsolve_q_dalembertian(coefficients, n))


def _mixed_second_order() -> Expr:
    r = (n + c**n)/(n + 1 + c**(n + 1))
    r1 = (n + 1 + c**(n + 1))/(n + 2 + c**(n + 2))
    return cancel((n + 2 + c**(n + 2))*(y(n + 2) - (r1 + c**n)*y(n + 1) + c**n*r*y(n)))


Q_EQUATIONS: list[Expr] = [
    y(n + 1) - (1 - c**(n + 1))*y(n),
    y(n + 2) - c*(c + 1)*c**n*y(n + 1) + c**(2*n + 2)*y(n),
    y(n + 2) - (c + 1)*c**n*y(n + 1) + c**(2*n + 1)*y(n),
    y(n + 2) - 3*2**n*y(n + 1) + 2**(2*n + 1)*y(n),
    y(n + 2) - (1 + c**n)*y(n + 1) + c**n*y(n),
    y(n + 2) - 2*c*c**n*y(n + 1) + c*c**(2*n)*y(n),
    y(n + 1) - (1 - c**(n + 1))*y(n) - 1,
    y(n + 1) - c**n*y(n) - c**(n*(n + 1)/2),
    (1 - c**(n + 1 - m))*y(n + 1) - (1 - c**(n + 1))*y(n),
    y(n + 2) - (c**30 + c**n)*y(n + 1) + c**30*c**n*y(n),
    (n + c**n)*y(n + 1) - y(n),
    (n + 1 + c**(n + 1))*y(n + 1) - (n + c**n)*y(n),
    y(n + 1) - (n + c**n)*y(n) - 1,
    y(n + 1) - (n + c**n)*y(n),
    y(n + 1) - c**n*y(n),
    (n + (-1)**n)*y(n + 1) - y(n),
    y(n + 1) - 2**n*3**(n*n)*y(n),
    _mixed_second_order()]


@pytest.mark.parametrize('equation', Q_EQUATIONS, ids=str)
def test_q_recurrences(equation: Expr) -> None:
    _agree(lambda: _op('rsolve', 'rsolve', equation, y(n), Tuple()), lambda: rsolve(equation, y(n)))


# ---------------------------------------------------------------------------
# nonlinear recurrences and systems

NONLINEAR: list[tuple[Equation, dict[Expr, Expr]]] = [
    (y(n + 2) - y(n + 1) - y(n), {y(0): ZERO, y(1): ONE}),
    (y(n + 1) - 2*y(n) - 1, {ZERO: ZERO}),
    (Eq(y(n), n*y(n - 1)), {ZERO: ONE}),
    (Eq(y(n + 1), 3*y(n)**2), {y(0): Integer(2)}),
    (y(n + 2) - y(n + 1)*y(n), {ZERO: Integer(2), ONE: Integer(3)}),
    (Eq(y(n + 2), 5*y(n)**2/y(n + 1)), {ZERO: Integer(2), ONE: Integer(3)}),
    (Eq(y(n + 1), -y(n)**3), {y(0): Integer(-2)}),
    (Eq(y(n + 1), c*y(n)**3), {}),
    (Eq(y(n + 1), y(n)**2 + 1), {}),
    (Eq(y(n + 1), n*y(n)**2), {}),
    (Eq(y(n + 1), y(n)/(y(n) + 1)), {y(0): ONE}),
    (Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), {y(0): ZERO}),
    (Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), {}),
    (Eq(y(n + 1), (n + 1)*y(n)/(y(n) + 1)), {ZERO: ONE}),
    (y(n + 1)*y(n) + y(n + 1) - 3*y(n) - 2, {y(0): ONE}),
    (Eq(y(n + 1), (2*y(n) + 2)/(y(n) + 1)), {}),
    (Eq(y(n + 2), 1/y(n)), {}),
    (Eq(y(n), y(n - 1)/(y(n - 1) + 1)), {y(0): ONE}),
    (Eq(y(n + 2), y(n + 1)**2), {}),
    (Eq(y(n + 1), 3*y(n)**2), {u(0): Integer(2)})]


@pytest.mark.parametrize('equation,init', NONLINEAR, ids=str)
def test_nonlinear(equation: Equation, init: dict[Expr, Expr]) -> None:
    given = _pairs(init)
    _agree(lambda: _op('rsolve', 'rsolve', equation, y(n), given), lambda: rsolve(equation, y(n), _init(init)))
    _agree(lambda: _op('rsolve', 'rsolve_multiplicative', equation, y(n), given),
           lambda: rsolve_multiplicative(equation, y(n), _init(init)))
    _agree(lambda: _op('rsolve', 'rsolve_riccati', equation, y(n), given),
           lambda: rsolve_riccati(equation, y(n), _init(init)))


SYSTEMS: list[tuple[list[Eq], dict[Expr, Expr]]] = [
    ([Eq(X(n + 1), X(n) + y(n)), Eq(y(n + 1), y(n))], {X(0): ZERO, y(0): ONE}),
    ([Eq(X(n + 2), y(n) + 1), Eq(y(n + 1), X(n) + n)], {}),
    ([Eq(X(n + 1), y(n)), Eq(y(n), 2*X(n) + 2**n)], {X(0): ONE}),
    ([Eq(X(n + 1), y(n)), Eq(y(n), 2*X(n) + 2**n)], {y(0): Integer(3)}),
    ([Eq(X(n + 1) + y(n + 1), X(n)), Eq(2*X(n + 1) + 2*y(n + 1), y(n))], {}),
    ([Eq(X(n + 1) + y(n + 1), X(n)), Eq(2*X(n + 1) + 2*y(n + 1), y(n))], {X(0): ONE, y(0): ONE}),
    ([Eq(X(n + 1) + y(n + 1), 2*X(n)), Eq(X(n + 1) + y(n + 1), X(n) + y(n) + 1)], {}),
    ([Eq(X(n + 1), -y(n)), Eq(y(n + 1), X(n))], {X(0): ONE, y(0): ZERO}),
    ([Eq(X(n + 1), (n + 1)*X(n) + y(n)), Eq(y(n + 1), (n + 1)*y(n))], {X(0): ZERO, y(0): ONE}),
    ([Eq(X(n + 1), y(n)), Eq(y(n + 1), (n + 1)*(n + 2)*X(n))], {}),
    ([Eq(X(n + 1), (n + 1)*X(n) + y(n) + 2**n), Eq(y(n + 1), 2*y(n) + 1)], {X(0): ONE, y(0): ZERO}),
    ([Eq(X(n + 1), X(n)/(n + 1) + y(n)), Eq(y(n + 1), y(n)/(n + 1))], {}),
    ([Eq(X(n + 1), (n + 1)*X(n) + (2*n + 2)*y(n)), Eq(y(n + 1), (n + 1)*y(n) + 1)], {X(0): ONE, y(0): ONE}),
    ([Eq(X(n + 1), n + (n + 1)*X(n) + (2*n + 2)*y(n)), Eq(y(n + 1), (n + 1)*y(n) + 1)], {}),
    ([Eq(X(n + 2), X(n + 1) + X(n) + y(n)), Eq(y(n + 1), 2*y(n))], {X(0): ZERO, X(1): ONE, y(0): ONE}),
    ([Eq(X(n + 1), X(n) + y(n)), Eq(y(n + 1), y(n))], {X(3): Integer(5), y(0): ONE}),
    ([Eq(X(n + 1), X(n)), Eq(y(n + 1), y(n))], {X(-1): ONE}),
    ([Eq(a*X(n + 1), X(n) + y(n)), Eq(y(n + 1), y(n))], {y(0): ONE}),
    ([Eq(a*X(n + 1) + y(n + 1), X(n)), Eq(X(n + 1) + a*y(n + 1), y(n))], {}),
    ([Eq(X(n + 1), a*X(n) + y(n)), Eq(y(n + 1), y(n))], {}),
    ([Eq(X(n + 1), y(n)), Eq(y(n + 1), -a*X(n))], {}),
    ([Eq(n*X(n + 1), X(n) + y(n)), Eq(y(n + 1), y(n))], {}),
    ([Eq(X(n + 1) + y(n + 1), X(n) + y(n)), Eq(2*X(n + 1) + 2*y(n + 1), 2*X(n) + 2*y(n))], {}),
    ([Eq(X(n + 1), X(n)*y(n)), Eq(y(n + 1), y(n))], {})]


@pytest.mark.parametrize('equations,init', SYSTEMS, ids=str)
def test_systems(equations: list[Eq], init: dict[Expr, Expr]) -> None:
    functions = [X(n), y(n)]

    def python() -> Optional[list[Expr]]:
        found = rsolve_linear_system(equations, functions, _values(init))
        return None if found is None else [found[g] for g in functions]
    _agree(lambda: _op('rsolve', 'rsolve_system', Tuple(*equations), Tuple(*functions), _pairs(init)), python)


PASCAL = Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1))

BIVARIATE: list[tuple[Eq, dict[Expr, Expr]]] = [
    (PASCAL, {A(n, 0): ONE, A(0, k): KroneckerDelta(k, 0)}),
    (Eq(A(n, k), A(n - 1, k - 1) + A(n - 1, k)), {A(n, 0): ONE, A(0, k): Piecewise((1, Eq(k, 0)), (0, True))}),
    (Eq(A(n, k), A(n - 1, k) + A(n, k - 1) + A(n - 1, k - 1)), {A(n, 0): ONE, A(0, k): ONE}),
    (Eq(A(n + 1, k + 1), A(n, k + 1) + A(n + 1, k)), {A(n, 0): ONE, A(0, k): ONE}),
    (Eq(A(n + 1, k + 1), A(n, k) + A(n, k + 1) + 2**n), {A(n, 0): ONE, A(0, k): ONE}),
    (Eq(A(n + 1, k + 1), A(n, k) + A(n + 1, k)),
     {A(n, 0): KroneckerDelta(n, 0) + 5*KroneckerDelta(n, 2), A(0, k): ONE}),
    (PASCAL, {A(n, 0): ONE, A(0, k): ZERO, A(0, 0): ONE}),
    (Eq(A(n + 2, k + 1), 2*A(n + 1, k + 1) + A(n + 1, k) - A(n, k + 1) - A(n, k)),
     {A(0, k): ONE, A(1, k): k + 2, A(n, 0): n + 1}),
    (PASCAL, {A(n, 0): ONE}),
    (PASCAL, {A(n, 0): ONE, A(0, k): Integer(2)}),
    (Eq(A(n + 1, k + 1), a*A(n, k) + A(n, k + 1)), {A(n, 0): ONE, A(0, k): ONE}),
    (Eq(A(n + 1, k), A(n, k + 1)), {A(n, 0): ONE, A(0, k): ONE})]


@pytest.mark.parametrize('equation,boundary', BIVARIATE, ids=str)
def test_bivariate(equation: Eq, boundary: dict[Expr, Expr]) -> None:
    given = _pairs(boundary)
    _agree(lambda: _op('rsolve', 'rsolve_bivariate', equation, A(n, k), given),
           lambda: rsolve_bivariate(equation, A(n, k), _values(boundary)))
    _agree(lambda: _op('rsolve', 'rsolve', equation, A(n, k), given),
           lambda: rsolve(equation, A(n, k), _values(boundary)))


# ---------------------------------------------------------------------------
# holonomic sequences

def _numbers(values: Numbers) -> Tuple:
    return Tuple(*[number_from_fraction(Fraction(v)) for v in values])


def _polynomials(operator: Sequence[Numbers]) -> Tuple:
    return Tuple(*[_numbers(p) for p in operator])


def _shown(found: Union[HolonomicSequence, HolonomicFunction, None]) -> Optional[Tuple]:
    """The form of the sequences and the series in the bridge."""
    if found is None:
        return None
    if isinstance(found, HolonomicFunction):
        return Tuple(_polynomials(found.coefficients), _numbers(found.initial), _numbers(found.inhomogeneous))
    return Tuple(_polynomials(found.coefficients), _numbers(found.initial), Integer(found.start))


def _holonomic(name: str, python: Callable[[], Union[HolonomicSequence, HolonomicFunction, None]], *args: Basic) -> None:
    _agree(lambda: _op('holonomic', name, *args), lambda: _shown(python()))


def _formal(s: FormalSolution) -> Tuple:
    return Tuple(number_from_fraction(s.factorial_power), s.base, Integer(s.multiplicity),
                 NONE if s.power is None else s.power)


def _estimate(e: Optional[AsymptoticEstimate]) -> Optional[Tuple]:
    if e is None:
        return None
    return Tuple(NONE if e.constant is None else e.constant, Integer(e.sign), number_from_fraction(e.factorial_power),
                 e.base, e.power, Symbol(e.method))


MOTZKIN = [sum(comb(j, 2*l)*comb(2*l, l)//(l + 1) for l in range(j//2 + 1)) for j in range(16)]
APERY = [sum(comb(j, l)**2*comb(j + l, l)**2 for l in range(j + 1)) for j in range(25)]

#: the coefficients, the first values and the start
Data = tuple[list[Numbers], Numbers, int]

SEQUENCES: list[Data] = [
    ([[-4, -2], [1, 2]], [1], 0),
    ([[-1], [-1], [1]], [0, 1], 0),
    ([[-3, -3], [-2, -5], [1, 4]], [1, 1], 0),
    ([[1, 3, 3, 1], [-34, -153, -231, -117], [1, 6, 12, 8]], [1, 5], 0),
    ([[-1, 1], [1, -3]], [1, Fraction(1, 3), 0, 0, 7], 0),
    ([[], [-1], [1]], [5, 2], 0),
    ([[-1, 5], [1]], [1], 0),
    ([[1]], [3, 4], 2),
    ([[1]], [], 0),
    ([[-1, 3], [0], [1]], [1, 1], 0),
    ([[1, 0], [-1, -1]], [0, 1], 1),
    ([[-4, -2], [1, 1]], [1], 0),
    ([[-1, -1], [1]], [1], 0),
    ([[-2, -1], [1]], [1], 0),
    ([[1, 1], [1]], [-1], 0),
    ([[-1, 0, -1], [1, 0, 3]], [1], 0),
    ([[-2], [1], [1]], [2, -1], 0),
    ([[-1, -1], [-1, -1], [1]], [1, 0], 0),
    ([[2, 6, 4], [-3, -6], [1]], [2, 3], 0),
    ([[2], [-5], [2]], [1, Fraction(1, 2)], 0),
    ([[-4], [0], [1]], [2, 0], 0),
    ([[4], [-4], [1]], [0, 2], 0),
    ([[-1, -1], [-1], [1]], [1, 1], 0),
    ([[3, 1, -1], [3, -1, 2]], [-4], 0),
    ([[3, 2, -2], [-3, 1, 1], [2, -2, -1]], [-1, -1, Fraction(-4, 3)], 1),
    ([[-3, 1], [-2, 0], [2, 1]], [2, -1], 0),
    ([[-2, 3, -3], [2, -3, 2], [3, 0, 2]], [-2, Fraction(1, 3)], 0)]

#: data which the constructor refuses
REFUSED: list[Data] = [([[-1], [-1], [1]], [0], 0), ([[-1], [-1], [1]], [0, 1, 1, 3], 0), ([[0], [0]], [1], 0),
                       ([[1]], [], -1), ([[-1, 1], [1, -3]], [1, Fraction(1, 3)], 0)]


def _given(data: Data) -> Tuple:
    return Tuple(_polynomials(data[0]), _numbers(data[1]), Integer(data[2]))


@pytest.mark.parametrize('data', SEQUENCES + REFUSED, ids=str)
def test_sequences(data: Data) -> None:
    given = _given(data)
    _holonomic('new', lambda: HolonomicSequence(*data), given)
    if data in REFUSED:
        return
    s = HolonomicSequence(*data)
    assert _op('holonomic', 'terms', given, Integer(40)) == _numbers(s.terms(40))
    _agree(lambda: _op('holonomic', 'zero_from', given), s.zero_from)
    _agree(lambda: _op('holonomic', 'recurrence', given, A(n)), lambda: s.recurrence(A, n))
    _holonomic('partial_sums', s.partial_sums, given)
    _holonomic('shifted', lambda: s.shifted(3), given, Integer(3))
    _holonomic('scaled', lambda: s.scaled(Fraction(-2, 3)), given, Rational(-2, 3))
    _holonomic('add_number', lambda: s + 1, given, ONE)
    _holonomic('minimized', s.minimized, given, NONE)
    _holonomic('apply_operator', lambda: s.apply_operator([[1, 0], [2], [-1, 1]]), given,
               _polynomials([[1, 0], [2], [-1, 1]]))
    for homogeneous in (False, True):
        _agree(lambda: _op('holonomic', 'differential_equation', given, f(x), Integer(int(homogeneous))),
               lambda: s.differential_equation(f, x, homogeneous))
    _agree(lambda: _op('holonomic', 'formal_solutions', given), lambda: [_formal(e) for e in s.formal_solutions()])
    _agree(lambda: _op('holonomic', 'asymptotic_estimate', given), lambda: _estimate(s.asymptotic_estimate()))


@pytest.mark.parametrize('first,second', [(0, 0), (0, 1), (1, 2), (4, 10), (7, 1), (12, 13), (23, 24), (25, 26)])
def test_closure_properties(first: int, second: int) -> None:
    given, other = _given(SEQUENCES[first]), _given(SEQUENCES[second])
    s, t = HolonomicSequence(*SEQUENCES[first]), HolonomicSequence(*SEQUENCES[second])
    _holonomic('add', lambda: s + t, given, other)
    _holonomic('sub', lambda: s - t, given, other)
    _holonomic('mul', lambda: s*t, given, other)
    _holonomic('cauchy_product', lambda: s.cauchy_product(t), given, other)
    assert _op('holonomic', 'equals', given, other) == int(s.equals(t))


def test_minimized() -> None:
    fibonacci = HolonomicSequence(*SEQUENCES[1])
    cassini = fibonacci.shifted(1)*fibonacci.shifted(1) - fibonacci*fibonacci.shifted(2)
    given = _shown(cassini)
    assert given is not None
    _holonomic('minimized', cassini.minimized, given, NONE)


GUESSED: list[list[int]] = [
    MOTZKIN, APERY, [comb(2*j, j)//(j + 1) for j in range(12)],
    [2**j for j in range(15)] + [2**15 + 1, 2**16 + 2, 2**17 + 4],
    [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53], [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89],
    [j*j for j in range(11)], [int_factorial(j) for j in range(12)], [1, 1, 1, 1, 1, 1, 1, 1, 2, 3], [3] + [0]*9]


@pytest.mark.parametrize('terms', GUESSED, ids=str)
def test_guessing(terms: list[int]) -> None:
    given = _numbers(terms)
    _holonomic('guess', lambda: guess_holonomic_sequence(terms), given, NONE, NONE, NONE)
    _holonomic('find', lambda: find_linear_recurrence(terms), given, NONE, NONE)
    _holonomic('find', lambda: find_linear_recurrence(terms, max_order=1), given, ONE, NONE)
    _holonomic('guess', lambda: guess_holonomic_sequence(terms[:3], check=3), _numbers(terms[:3]), NONE, NONE,
               Integer(3))


RECURRENCES: list[tuple[Equation, list[int]]] = [
    (Eq((n + 2)*y(n + 1), (4*n + 2)*y(n)), [1]),
    (Eq(y(n), y(n - 1) + y(n - 2)), [0, 1]),
    (y(n + 2) - 2*y(n + 1), [7, 1]),
    (y(n + 1) - y(n) - y(n)/(n + 1), [1]),
    (y(n + 1) - y(n)**2, [1]),
    (y(2*n) - y(n), [1]),
    (y(n + 1) - y(n) - n**2, [0]),
    ((n + 1)*y(n + 1) - y(n) - 1, [2]),
    (y(n + 2) - y(n + 1) - y(n), [2, 1])]


@pytest.mark.parametrize('equation,initial', RECURRENCES, ids=str)
def test_parsed_recurrences(equation: Equation, initial: list[int]) -> None:
    given = _numbers(initial)
    _holonomic('holonomic_sequence', lambda: holonomic_sequence(equation, y(n), initial), equation, y(n), given)
    _agree(lambda: _op('holonomic', 'to_ode', equation, y(n), f(x), given),
           lambda: recurrence_to_differential_equation(equation, y(n), f(x), initial))
    _agree(lambda: _op('holonomic', 'to_ode', equation, y(n), f(x), NONE),
           lambda: recurrence_to_differential_equation(equation, y(n), f(x)))


ODES: list[tuple[Equation, list[int]]] = [
    (Eq(f(x).diff(x, 2), x*f(x)), [1, 0]),
    (Eq((1 - 4*x)*f(x).diff(x), 2*f(x)), [1]),
    (Eq(f(x).diff(x), f(x) + x**2), [1]),
    (Eq(f(x).diff(x, 2), -f(x)), [0, 1]),
    (Eq(f(x).diff(x, 2), -f(x)), [0]),
    (x*f(x).diff(x, 2) + f(x).diff(x) + x*f(x), [1]),
    (x*f(x).diff(x, 2) + f(x).diff(x) + x*f(x), [1, 1]),
    (Eq(f(x).diff(x), f(x) + 1), [0]),
    (Eq(f(x).diff(x), f(x)**2), [1])]


@pytest.mark.parametrize('equation,initial', ODES, ids=str)
def test_differential_equations(equation: Equation, initial: list[int]) -> None:
    _holonomic('holonomic_function', lambda: holonomic_function(equation, f(x), initial), equation, f(x),
               _numbers(initial))

    def python() -> Tuple:
        recurrence, start = differential_equation_to_recurrence(equation, f(x), y(n))
        return Tuple(recurrence, Integer(start))
    _agree(lambda: _op('holonomic', 'to_recurrence', equation, f(x), y(n)), python)
    try:
        series = holonomic_function(equation, f(x), initial)
    except ValueError:
        return
    given = _shown(series)
    assert given is not None
    _holonomic('homogeneous', series.homogeneous, given)
    _holonomic('function_sequence', series.sequence, given)
    _agree(lambda: _op('holonomic', 'function_expr', given, f(x)), lambda: series.as_expr(f, x))
