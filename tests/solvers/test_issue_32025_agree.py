"""The Diophantine equations and the recurrences of sympy/sympy#32025 in the
Rust port, against the Python on the inputs of its regression tests
(``solvers/tests/test_diophantine.py``,
``solvers/tests/test_recurr_issue_32025.py``)."""
from __future__ import annotations

import re
from itertools import islice, product
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import pytest

from sympy_extras.core import Eq, Expr, Float, Function, Gt, I, Integer, Rational, Symbol, Tuple, expand, sqrt
from sympy_extras.core import eq as equality
from sympy_extras.core.basic import Basic
from sympy_extras.functions import Piecewise, factorial
from sympy_extras.solvers.diophantine import (PQa, diop_bf_DN, diop_DN, diop_solve, diop_ternary_quadratic,
                                               diophantine, find_DN, transformation_to_DN)
from sympy_extras.solvers.recurr import (is_recurrence_solution, rsolve_dalembertian, rsolve_hypergeometric,
                                         rsolve_linear, rsolve_liouvillian, rsolve_polynomial)
from sympy_extras.solvers.rsolve import rsolve

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, y, z, w, t = (Symbol(name, integer=True) for name in 'xyzwt')
n, m, a = Symbol('n'), Symbol('m'), Symbol('a')
C0 = Symbol('C0')
f, g = Function('y'), Function('z')
NONE = Symbol('NONE')


# ---------------------------------------------------------------------------
# Diophantine equations

def _plain(v: object) -> object:
    """A result without the types which differ between the two: sequences
    are tuples, sets are frozen, integers are Python's."""
    if v is None or v == NONE:
        return None
    if isinstance(v, Integer):
        return v.p
    if isinstance(v, Tuple):
        return tuple(_plain(e) for e in v.args)
    if isinstance(v, (list, tuple)):
        return tuple(_plain(e) for e in v)
    if isinstance(v, (set, frozenset)):
        return frozenset(_plain(e) for e in v)
    return v


def _outcome(call: Callable[[], object]) -> object:
    """The result, or the name of the exception."""
    try:
        return _plain(call())
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _same(python: Callable[[], object], name: str, *args: Union[Basic, int]) -> object:
    """The result of Python, equal to that of the Rust function ``name``."""
    given = [Integer(v) if isinstance(v, int) else v for v in args]
    expected = _outcome(python)
    found = _outcome(lambda: rc.logic_call('diophantine', [Symbol(name), *given]))
    if isinstance(expected, frozenset) and isinstance(found, tuple):
        assert len(set(found)) == len(found)
        found = frozenset(found)
    assert found == expected, (name, args)
    return expected


def _solved(equation: Basic, permute: bool = False) -> object:
    python: Callable[..., object] = diophantine
    return _same(lambda: python(equation, permute=permute), 'diophantine', equation, NONE, NONE, int(permute))


def test_pell_equations_with_a_square() -> None:
    assert _same(lambda: diop_DN(9, -5), 'diop_DN', 9, -5) == ((2, 1),)
    for D in [1, 4, 9, 16, 25]:
        for N in range(-30, 31):
            _same(lambda: diop_DN(D, N), 'diop_DN', D, N)
            _same(lambda: diop_bf_DN(D, N), 'diop_bf_DN', D, N)
    # the fundamental solutions stay SymPy's
    for D in [2, 3, 5, 7, 13, 21, 61]:
        for N in range(-20, 21):
            _same(lambda: diop_DN(D, N), 'diop_DN', D, N)


def test_continued_fractions() -> None:
    for D in [2, 3, 4, 5, 7, 13, 61]:
        for Q0 in [q for q in range(-9, 10) if q]:
            for P0 in range(-10, 11):
                if (P0*P0 - D) % abs(Q0) == 0 and D != 4:
                    _same(lambda: list(islice(PQa(P0, Q0, D), 8)), 'PQa', P0, Q0, D, 8)


def test_transformations_without_a_square() -> None:
    for a_, b, c, d, e, h in product((-2, 0, 1), (-1, 0, 2), (0, 1), (0, 3), (-1, 0), (0, 2)):
        equation = a_*x**2 + b*x*y + c*y**2 + d*x + e*y + h
        if not equation.has(x) or not equation.has(y):
            continue
        _same(lambda: transformation_to_DN(equation), 'transformation_to_DN', equation)
        _same(lambda: find_DN(equation), 'find_DN', equation)
    assert _same(lambda: find_DN(x*y - 3*y**2 + 1), 'find_DN', x*y - 3*y**2 + 1) == (1, 12)
    assert _same(lambda: find_DN(x + y**2), 'find_DN', x + y**2) == 'ValueError'


def test_ternary_forms() -> None:
    for equation in [x*y + x*z, x*y + 2*y*z, (x + y)**2 - z**2, 2*x*z - y*z, (x + y + z)**2,
                     (x - 2*y + 3*z)*(2*x + y - z), 2*x**2 + 3*y**2 - 11*z**2, x**2 + y**2 - z**2,
                     x**2 + y**2 - 3*z**2]:
        _same(lambda: diop_ternary_quadratic(equation), 'diop_ternary_quadratic', equation)
        _same(lambda: diop_solve(equation), 'diop_solve', equation)
        _solved(equation)


xo, xe = Symbol('x', integer=True, odd=True), Symbol('x', integer=True, even=True)
xp, xn = Symbol('x', integer=True, positive=True), Symbol('x', integer=True, nonpositive=True)
yp, zp = Symbol('y', integer=True, positive=True), Symbol('z', integer=True, positive=True)
A, B, C, P, Q = (Symbol(name, integer=True) for name in 'abcpq')
DN = Symbol('d', integer=True, negative=True)
T0, N1, N2 = (Symbol(name, integer=True) for name in ('t_0', 'n1', 'n2'))
TEN = [Symbol('x%d' % i, integer=True, positive=(i == 0)) for i in range(10)]

EQUATIONS: list[Expr] = [
    # permute after factoring (SD3)
    (x**4 + y**4 - 17)**2, x*(x**4 + y**4 - 17), (x**2 + y**2 + z**2 - 5)**2,
    (x**2 + y**2 + z**2 - 5)*(x**2 + y**2 + z**2 - 6), (x**4 + y**4 - 17)*(z - 1), (x**2 + y**2 + z**2 - 5)*(x*y - 2),
    # assumptions (SD4, SD5)
    xo**4 + y**4 - 97, xe**2 + y**2 + z**2 - 14, xp**2 + y**2 + z**2 - 4, xp**2 + y**2 - 25, xn**4 + y**4 - 17,
    xp*y - 6, xp**2 + y**2 + z**2 - 14,
    # families (TQ2)
    xp**2 + xp*yp - zp**2, A**2 + B**2 + C**2 - DN**2,
    # names of the parameters (SD1)
    (Q - 1)*(A**2 + B**2 - P**2), A**2 + B**2 - P**2, P**2 + Q**2 - A**2, A*B - P**2, (t + T0)*(N1 - N2),
    # the trivial solution (SD2, SD7)
    (x**2 + y**2 + z**2)*(w - 1), (x**2 + y**2 + z**2)*(x**2 + y**2 + z**2 - 1), (x**2 + y**2 - 3*z**2)*(x*y - 2),
    (w**2 + 2*y**2 - 7)*(x**2 + x*y + 5*y**2 + 2*z**2), x**6 + y**6, x**10 + y**10]


@pytest.mark.parametrize('equation', EQUATIONS, ids=str)
def test_equations(equation: Expr) -> None:
    _solved(equation)
    _solved(equation, True)


def test_ten_squares_with_an_assumption() -> None:
    # a search, not the 10!*2**10 signed permutations
    found = _solved(sum((u**2 for u in TEN), Integer(-30)))
    assert isinstance(found, frozenset) and len(found) == 12


def test_equations_without_unknowns_and_booleans() -> None:
    _solved(Eq(x, y))
    assert _solved(Eq(x, x)) == frozenset() and _solved(Eq(2*x, x + x)) == frozenset()
    for bad in [equality(x, x), equality(x + 1, x), Gt(x, 0)]:
        assert _solved(bad) == 'TypeError'


# ---------------------------------------------------------------------------
# recurrences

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
    return rc.logic_call('floats', [Symbol(call), Symbol(name), *args])


def _pairs(init: Mapping[Expr, Expr]) -> Tuple:
    return Tuple(*[Tuple(key, value) for key, value in init.items()])


def _linear(equation: Expr, init: Optional[Mapping[Expr, Expr]] = None) -> str:
    """:func:`rsolve_linear` and :func:`rsolve` of the two, the text of the
    first one."""
    linear: Callable[..., Any] = rsolve_linear
    front: Callable[..., Any] = rsolve
    given = NONE if init is None else _pairs(init)
    _agree(lambda: _op('rsolve', 'rsolve', equation, f(n), _pairs(init or {})), lambda: front(equation, f(n), init))
    return _agree(lambda: _op('recurr', 'rsolve_linear', equation, f(n), given), lambda: linear(equation, f(n), init))


def test_gaussian_coefficients() -> None:
    equation = f(n + 2) - 2*(1 + I)*f(n + 1) + 2*I*f(n)
    assert _linear(equation) != 'None'
    _linear(equation, {f(0): Integer(1), f(1): Integer(3)})


def test_errors() -> None:
    assert _linear((n + 1)*f(n) - n*f(n) - f(n)) == 'ValueError'
    assert _linear((n + 1)*f(n) - n*f(n) - f(n) - 1) == 'ValueError'
    one = Integer(1)
    for key in [Float(1.9), g(Integer(1)), f(Rational(3, 2)), Rational(1, 2)]:
        # (the keys of rsolve may be indices, those of rsolve_linear are values)
        linear: Callable[..., Any] = rsolve_linear
        front: Callable[..., Any] = rsolve
        equation = f(n + 1) - 2*f(n)
        assert _agree(lambda: _op('recurr', 'rsolve_linear', equation, f(n), _pairs({key: one})),
                      lambda: linear(equation, f(n), {key: one})) == 'ValueError'
        assert _agree(lambda: _op('rsolve', 'rsolve', equation, f(n), _pairs({key: one})),
                      lambda: front(equation, f(n), {key: one})) == 'ValueError'


LINEAR: list[Expr] = [
    # a denominator multiplied out (RH10)
    f(n + 1) - f(n) + n/(factorial(n)*(n + 1)),
    f(n + 1) - f(n) - 1/((n + 1)*(n + 2)*factorial(n)),
    # polynomial right-hand sides (PR1, RH7)
    f(n + 1) - a*f(n) - 1,
    f(n + 1) - a*f(n) - n**2 - 2**n,
    f(n + 2) - 2*f(n + 1) + f(n) - a,
    (n + m)*(n + 2)*f(n) - (n + m)*n*f(n + 1) - expand((n + m)*((n + 2)*n**3 - n*(n + 1)**3)),
    (n + 2)*(n + m + 1)*f(n) - n*(n + m)*f(n + 1) - expand((n + 2)*(n + m + 1) - n*(n + m)),
    f(n + 1) - f(n) - n**3 + n,
    f(n + 1) - sqrt(2)*f(n) - n,
    # cases from the leading coefficient
    -3*(n + 3)*(n + m)*f(n) + 3*(n + 2)*(n + m)*f(n + 1)
    - (12*m*n**3 + 45*m*n**2 - 3*m*n - 3*m + 12*n**4 + 45*n**3 - 3*n**2 - 3*n),
    # the content
    (n + 2)*(f(n + 2) - f(n + 1) - f(n)),
    (n + 2)*(f(n + 1) - 2*f(n)) - n*(n + 2),
    (n + 2)*(f(n + 1) - f(n)) - 1,
    (n - 2)*(n + 3)*(f(n + 1) - 2*f(n))]


@pytest.mark.parametrize('equation', LINEAR, ids=str)
def test_linear(equation: Expr) -> None:
    assert _linear(equation) != 'None'


def test_cases_with_an_initial_value() -> None:
    equation = f(n + 1) - a*f(n) - 1
    found = rsolve_linear(equation, f(n))
    assert isinstance(found, Piecewise)
    _linear(equation, {f(0): Integer(2)})


FLOATS: list[tuple[Expr, Optional[dict[Expr, Expr]]]] = [
    (f(n + 1) - f(n) - Float(0.5), None),
    (f(n + 1) - f(n) - Float(0.5), {f(0): Integer(2)}),
    (f(n + 1) - 2*f(n), {f(0): Float(0.25)}),
    (Float(0.5)*n*f(n + 1) - Float(0.5)*(n + 1)*f(n) - Float(0.5), None),
    (f(n + 1) - Float('0.1', 30)*f(n) - 1, {f(0): Float(1.5)})]


@pytest.mark.parametrize('equation,init', FLOATS, ids=str)
def test_floats(equation: Expr, init: Optional[dict[Expr, Expr]]) -> None:
    assert _linear(equation, init) != 'None'


OPERATORS: list[Sequence[Expr]] = [
    [Float(1.0)*(n + 1), Float(-1.0)*n], [Float(0.5)*(n + 1), Float(-0.5)*n], [Float(1.0)*n, Float(-1.0)*(n + 2)],
    [Float(1.0)*n*(n + 1), Float(-2.0)*(n + 1)*(n + 2), Float(1.0)*(n + 2)*(n + 3)], [Float(-0.5), Integer(1)]]


@pytest.mark.parametrize('coefficients', OPERATORS, ids=str)
def test_operators_with_floats(coefficients: Sequence[Expr]) -> None:
    given = Tuple(*coefficients)
    for name, python in [('rsolve_polynomial', rsolve_polynomial), ('rsolve_hypergeometric', rsolve_hypergeometric),
                         ('rsolve_dalembertian', rsolve_dalembertian), ('rsolve_liouvillian', rsolve_liouvillian)]:
        _agree(lambda: _op('recurr', name, given, n), lambda: python(coefficients, n))


def test_checks_of_solutions_with_constant_coefficients() -> None:
    fibonacci: list[Expr] = [Integer(-1), Integer(-1), Integer(1)]
    golden = Rational(1, 2) + sqrt(5)/2
    for solution in [golden**n, n*golden**n, (n + 1)*2**n]:
        def rust() -> Any:
            return _op('recurr', 'is_recurrence_solution', Tuple(*fibonacci), n, solution, Integer(0), Integer(0),
                       Integer(6))
        assert str(rust()) == str(is_recurrence_solution(fibonacci, n, solution))


def test_cardano_roots() -> None:
    # RH6, RH9: minutes before
    _linear((n + 2)*(f(n + 3) - f(n + 1) - f(n)))
    _linear(f(n + 3) - f(n + 1) - f(n), {f(0): Integer(0), f(1): Integer(2), f(2): Integer(-1)})
