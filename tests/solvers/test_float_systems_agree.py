"""Systems with decimal coefficients in the Rust port of ``solve_system``
against the Python: solved over the rational values of the decimals, the
solutions rounded (refused before as not ported)."""
from __future__ import annotations

import pytest

from sympy_extras.core import Expr, Float, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.solvers.solvers import solve_system

from ..conftest import load
from ..numeric_agreement import assert_close

rc = load("sympy_extras_rs.core")

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')

SYSTEMS: list[list[Expr]] = [
    [Float(0.5)*x + y - 1, x - Float(1.5)*y], [x**2 - Float(2.0), y - x], [Float(0.5)*x*y - 1, x + y - 3],
    [Float(1.5)*x + a*y, x - y - Float(0.25)], [Float(0.5)*x + y - 1, x + 2*y - 3]]


def encoded(solutions: list[dict[Symbol, Expr]]) -> Basic:
    return Tuple(*[Tuple(*[Tuple(k, p[k]) for k in sorted(p, key=str)]) for p in solutions])


@pytest.mark.parametrize('i', range(len(SYSTEMS)))
def test_decimal_coefficients(i: int) -> None:
    def python() -> Basic:
        found = solve_system(SYSTEMS[i], [x, y])
        return Symbol('NONE') if found is None else encoded([{k: v for k, v in p.items() if isinstance(k, Symbol)}
                                                             for p in found])

    def rust() -> Basic:
        found = rc.logic_call('floats', [Symbol('solvers'), Symbol('system'), Tuple(*SYSTEMS[i]), Tuple(x, y)])
        if not isinstance(found, Tuple):
            assert isinstance(found, Basic)
            return found
        return Tuple(*[Tuple(*sorted(p.args, key=lambda pair: str(pair.args[0]))) for p in found.args])
    assert_close(rust, python)
