"""The known bugs of batch 32 in the solvers (sympy/sympy#32063 IT3 and
IT15, sympy/sympy#32046 DR5 and DR9, sympy/sympy#32079 UI5) in the Rust
port: the Python regression tests with the functions of the port in the
place of the Python ones, and the two compared on the same inputs."""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import E, Eq, Function, Integer, Rational, Symbol, Tuple, false, oo, pi, sqrt, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import (abs_, acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin, asinh, atan, atanh,
    cos, cot, sin)
from sympy_extras.sets import Interval, Reals, Set
from sympy_extras.solvers.diophantine import signed_permutations
from sympy_extras.solvers.isolation import isolate_real_roots
from sympy_extras.solvers.kovacic import rational_riccati
from sympy_extras.solvers.linear_ode import LinearOperator, hyperexponential_search
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_known_bugs_32 as known
from sympy_extras.solvers.transcendental import polynomialize

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x = Symbol('x', real=True)
X = Symbol('X')


def _call(group: str, *args: Basic) -> Basic:
    found = rc.logic_call(group, list(args))
    assert isinstance(found, Basic)
    return found


def _solve(statement: Basic, unknown: Symbol, domain: Optional[Set] = None) -> Basic:
    return _call('assume_solve', Tuple(statement), Tuple(unknown), Tuple(), NONE if domain is None else domain,
                 Symbol('False'), Symbol('formula'))


def _solveset(relation: Basic, unknown: Symbol, domain: Set) -> Basic:
    return _call('transcendental', Symbol('solveset'), relation, unknown, domain)


def _rational_riccati(r: Expr, v: Symbol) -> list[Basic]:
    return list(_call('first_order', Symbol('rational_riccati'), r, v).args)


def _riccati_ode(equation: Expr, f: AppliedUndef) -> Optional[Basic]:
    # (the time limit of the Python test: the settings of the two are apart)
    found = _call('first_order', Symbol('riccati_ode'), equation, f, Symbol('yes'), Integer(10))
    return None if found == NONE else found


def _outcome(f: Callable[[], Union[Basic, Sequence[Basic], None]]) -> str:
    """The result as text, or the name of the exception; a port gap fails."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    if found is None or found == NONE:
        return 'None'
    return str(found) if isinstance(found, Basic) else str(list(found))


#: the regression tests of the Python module, with the functions of the port
KNOWN: list[str] = [name for name in sorted(dir(known)) if name.startswith('test_')]


@pytest.mark.parametrize('name', KNOWN)
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known, 'solve', _solve)
    monkeypatch.setattr(known, 'solveset', _solveset)
    monkeypatch.setattr(known, 'rational_riccati', _rational_riccati)
    monkeypatch.setattr(known, 'riccati_ode', _riccati_ode)
    test: Callable[[], None] = getattr(known, name)
    test()


# ---------------------------------------------------------------------------
# the inverse functions inverted on their monotone pieces (#32063 IT3)

INVERSES: list[Callable[[Expr], Expr]] = [asin, acos, atan, acot, asec, acsc, asinh, acosh, atanh, acoth, asech, acsch]


@pytest.mark.parametrize('f', INVERSES, ids=[f.__name__ for f in INVERSES])
def test_monotone_pieces(f: Callable[[Expr], Expr]) -> None:
    relations: list[Boolean] = [f(x) > 0, f(x) <= 0, f(x) < 1, f(x) >= Rational(-1, 2), f(x) > 4, f(2*x - 1) <= 1]
    for relation in relations:
        found = _outcome(lambda: _solveset(relation, x, Reals))
        assert found == _outcome(lambda: solveset(relation, x, Reals)), relation
        assert _outcome(lambda: _solve(relation, x)) == _outcome(lambda: solve(relation, x)), relation


def test_composed_inverse_functions() -> None:
    relations: list[Boolean] = [1/acoth(x) >= 0, atanh(x**2 - 1) < 0, asech(abs_(x)) >= 5,
                                asinh(1 - 2*x) <= Rational(1, 2), asec(x)**2 > 1]
    for relation in relations:
        assert _outcome(lambda: _solve(relation, x)) == _outcome(lambda: solve(relation, x)), relation


# ---------------------------------------------------------------------------
# shifted angles, and the exact roots of trigonometric functions (#32063 IT15)

SHIFTED: list[Expr] = [
    cos(x/2)*cos(x + pi/4)*cot(x/2) - 2, sin(x + pi/3) - cos(x), sin(2*x + pi/6) + sin(x),
    cos(x + pi/4) + sin(3*x), sin(x + pi/7) - cos(x), sin(x + 1) - cos(x), sin(x**2 + pi/4) - cos(x)]


@pytest.mark.parametrize('case', range(len(SHIFTED)))
def test_shifts_expanded(case: int) -> None:
    formula = Eq(SHIFTED[case], 0)
    expected = polynomialize(formula, x)
    found = _call('transcendental', Symbol('polynomialize'), formula, x)
    if expected is None:
        assert found == NONE
        return
    # (the variables are dummies: the formulas are compared as they are printed)
    assert [str(a) for a in found.args] == [str(a) for a in (
        expected.formula, expected.variable, expected.argument, expected.family, expected.order, expected.special)]


ROOTS: list[tuple[Expr, Set]] = [
    (cos(x/2)*cos(x + pi/4)*cot(x/2) - 2, Interval(Integer(1), Integer(6))),
    ((cos(x/2)*cos(x + pi/4)).diff(x), Interval(Integer(0), 4*pi)),
    (sin(x) + cos(2*x), Interval(Integer(-3), Integer(7))),
    (sqrt(2)*sin(x) + cos(3*x), Interval(Integer(0), 2*pi)),
    (sin(x) + sqrt(2)*cos(x) - sqrt(3), Interval(Integer(0), Integer(5))),
    (sin(1 - 2*x) - Rational(1, 3), Interval(Integer(0), Integer(4))),
    (cos(x) + 1, Interval(Integer(-10), Integer(10))),
    (sin(x) - 2, Interval(Integer(0), Integer(5)))]


@pytest.mark.parametrize('case', range(len(ROOTS)))
def test_trigonometric_roots(case: int) -> None:
    f, domain = ROOTS[case]
    found = _call('isolation', Symbol('isolate'), f, x, domain, Integer(4))
    expected = isolate_real_roots(f, x, domain)
    assert (None if found == NONE else [str(r) for r in found.args]) \
        == (None if expected is None else [str(r) for r in expected])


# ---------------------------------------------------------------------------
# linear and Riccati equations (#32046 DR5, DR9)

def test_exponents_in_the_constants() -> None:
    y: AppliedUndef = Function('y')(X)
    equations: list[Expr] = [
        X**2*y.diff(X, 2) - (pi**2 - pi)*y, X**2*y.diff(X, 2) - (E**2 + E)*y, X**2*y.diff(X, 2) - 6*y,
        X**2*y.diff(X, 2) - pi*y, (X - 1)**2*y.diff(X, 2) - (pi**2 - pi)*y,
        X**2*y.diff(X, 2) + X*y.diff(X) - pi**2*y, X**2*y.diff(X, 2) + X*(1 - 2*pi)*y.diff(X) + (pi**2 - 1)*y]
    for equation in equations:
        found, complete = hyperexponential_search(LinearOperator.from_equation(equation, y))
        got = _call('first_order', Symbol('hyperexponential_search'), equation, y)
        assert str(got.args[0]) == str(Tuple(*found)), equation
        assert got.args[1] == (true if complete else false), equation


def test_rational_riccati() -> None:
    for r in [(pi**2 - pi)/X**2, (E**2 + E)/X**2, 6/X**2, pi/X**2, Integer(1), (pi**2 - pi)/(X + 2)**2]:
        assert _outcome(lambda: _rational_riccati(r, X)) == _outcome(lambda: rational_riccati(r, X)), r


# ---------------------------------------------------------------------------
# diophantine equations (#32079 UI5)

def test_signed_permutations_are_unique() -> None:
    cases: list[tuple[int, ...]] = [(1, -1), (1, 1), (-2, 0, 2), (0, 0), (2, -2, 2), (1, 2, -1, 0), (3,), (), (0, 1)]
    for t in cases:
        found = _call('diophantine', Symbol('signed_permutations'), Tuple(*[Integer(v) for v in t]))
        assert [tuple(int(str(v)) for v in row.args) for row in found.args] == list(signed_permutations(t)), t
