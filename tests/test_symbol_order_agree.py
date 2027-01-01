"""Symbols sorted by their names, as in Python, and not by their printed form:
a dummy ``_x0`` is printed with an underscore, which sorts before the letters,
so the Rust functions took another path for it than for ``x0``."""
from __future__ import annotations
from typing import Final
import pytest
from sympy_extras.core import Basic, Dummy, Expr, Symbol, Tuple, lt
from sympy_extras.functions import sqrt
from sympy_extras.integrals.indefinite import verified_antiderivative

rc = pytest.importorskip('sympy_extras_rs.core')

b: Final[Symbol] = Symbol('b')
VARIABLES: Final[list[Symbol]] = [Symbol('x'), Symbol('a'), Symbol('_x0'), Dummy('x0'), Dummy('a'), Dummy('z')]


@pytest.mark.parametrize('case', range(len(VARIABLES)))
def test_radicals_in_a_dummy_variable(case: int) -> None:
    v = VARIABLES[case]
    integrands: list[Expr] = [1/(v*sqrt(v - b)), 1/sqrt(v**2*(v - b)), 1/(v*sqrt(v + b))]
    for f in integrands:
        found: Basic = rc.logic_call('indefinite', [Symbol('verified'), f, v, Tuple(lt(b, 0))])
        expected = verified_antiderivative(f, v, [lt(b, 0)])
        assert expected is not None
        assert str(found.args[0]) == str(expected[0])
