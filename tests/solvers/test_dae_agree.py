"""The Rust port of the simplifications of the solutions of linear
differential-algebraic systems (``solvers/dae.py``) against the Python, on
the 3x3 system of ``solvers/tests/test_dae_native.py``."""
from __future__ import annotations

import re

from sympy_extras.core import Integer, Rational, Symbol, Tuple
from sympy_extras.core.logic import true
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.matrices import ExprMatrix
from sympy_extras.solvers.dae import dsolve_dae

from ..conftest import load

rc = load("sympy_extras_rs.core")
x, a = Symbol('x'), Symbol('a')
NONE = Symbol('NONE')


def _matrix(m: ExprMatrix) -> Tuple:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _norm(r: object) -> str:
    return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', str(r))


def test_a_system_with_a_parameter() -> None:
    # (the bugs: 23 s in the round trips between hyperbolic functions and exponentials, and 127 s in the
    # simplification of the whole components, so that the cases a = -1/2 and a = 1 were never reached)
    A = ExprMatrix.from_rows([[1, 1, 0], [0, 1, 0], [1, 2, 0]])
    B = ExprMatrix.from_rows([[-a - 1, 2, -3], [a - 5, 6 - 2*a, 4*a - 6], [2*a - 1, 1 - 2*a, 4*a]])
    at = B.applyfunc(lambda e: e.subs(a, Rational(-1, 2)))
    found = rc.logic_call('systems', [Symbol('dsolve_dae'), _matrix(A), _matrix(at), NONE, x])
    expected = dsolve_dae(A, at, None, x)
    assert _norm(found) == _norm(Tuple(_matrix(expected.solution), Tuple(*expected.constants), Integer(expected.index)))
    found = rc.logic_call('systems', [Symbol('dsolve_dae'), _matrix(A), _matrix(B), NONE, x])
    entries = found.args[0].args[2].args
    assert len(entries) == 3 and all(isinstance(entry, Piecewise) for entry in entries)
    for value in (Rational(-1, 2), Integer(1), Integer(2)):
        B_at = B.applyfunc(lambda e: e.subs(a, value))
        y_at = Tuple(Integer(3), Integer(1), Tuple(*[entry.subs(a, value) for entry in entries]))
        assert not y_at.has(Piecewise)
        assert rc.logic_call('systems', [Symbol('check_dae'), _matrix(A), _matrix(B_at), NONE, y_at, x]) == true, value
