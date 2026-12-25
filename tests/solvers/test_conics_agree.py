"""The Rust port of ``solvers.conics`` (the integer zeros of ternary
quadratic forms) and of the families which ``solve`` writes with it: the
Python regression tests with the functions of the port, and random forms
of small and large coefficients against the Python module."""
from __future__ import annotations

import random
from typing import Any

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Rational, Symbol, Tuple
from sympy_extras.sets import Integers
from sympy_extras.solvers import conics
from sympy_extras.solvers.tests import test_conics as known

from ..conftest import load

NONE = Symbol('NONE')
x, y, z = Symbol('x'), Symbol('y'), Symbol('z')


def _solve(statements: Any, unknowns: Any, assumptions: Any = None, domain: Any = None) -> Any:
    items = list(statements) if isinstance(statements, list) else [statements]
    return load('sympy_extras_rs.core').logic_call('assume_solve', [
        Tuple(*items), Tuple(*unknowns), Tuple(*(assumptions or [])), NONE if domain is None else domain,
        Symbol('False'), Symbol('formula')])


@pytest.mark.parametrize('name', [name for name in dir(known) if name.startswith('test_')])
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    port = load('sympy_extras_rs.solvers.conics')
    monkeypatch.setattr(known, 'cone_families', port.cone_families)
    monkeypatch.setattr(known, 'cone_point', port.cone_point)
    monkeypatch.setattr(known, 'solve', _solve)
    getattr(known, name)()


@pytest.mark.parametrize('size, count', [(3, 300), (12, 200), (200, 60), (10**15, 20)])
def test_random_forms(size: int, count: int) -> None:
    port = load('sympy_extras_rs.solvers.conics')
    rng = random.Random(size)

    def coefficient() -> int:
        return rng.randint(-size, size)

    for i in range(count):
        mixed = i % 2 == 0
        form = (coefficient(), coefficient(), coefficient(), coefficient() if mixed else 0,
                coefficient() if mixed else 0, coefficient() if mixed else 0)
        assert port.cone_families(form) == conics.cone_families(form), form
        if conics._determinant(form) != 0:
            assert port.cone_point(form) == conics.cone_point(form), form


def test_solve() -> None:
    k, m, n = (Symbol(name, integer=True) for name in 'kmn')
    problems: list[tuple[Any, list[Symbol], Any]] = [
        (Eq(2*x**2 + y**2, 2*z**2), [x, y, z], Integers), (Eq(x**2 + y**2, z**2), [x, y, z], Integers),
        (Eq(x**2/2 + Rational(1, 3)*y**2, z**2), [x, y, z], Integers), (Eq(x*y, z**2), [z, x, y], Integers),
        (Eq(x**2 + y**2, 3*z**2), [x, y, z], Integers), (Eq(k**2 + m**2, 2*n**2), [k, m, n], None),
        (Eq(x**2 + x*y + y**2, 7*z**2), [x, y, z], Integers)]
    for equation, unknowns, domain in problems:
        expected = solve(equation, unknowns, domain=domain)
        assert str(_solve(equation, unknowns, None, domain)) == str(expected), equation
        assert _solve(equation, unknowns, None, domain) == expected, equation
    assert Integer(0) in solve(Eq(x**2 + y**2, 3*z**2), [x, y, z], domain=Integers).args[0].args
