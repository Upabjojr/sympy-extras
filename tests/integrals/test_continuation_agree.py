"""The Rust port of the fixes of 23e41e16 (#53, the wrong branch of the
Marichev-Slater continuation) against the Python: the G-function expanded
on the principal sheet of its argument, the samples under conditions
beyond the SAT solver, the regions proved empty, the values checked under
their conditions and the poles which could not be placed."""
from __future__ import annotations

import random
import re
from typing import Callable

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import or_
from sympy_extras.functions import Abs, arg, cos
from sympy_extras.integrals.conditions import sample_values, satisfiable_region
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.marichev import mellin_integrate
from sympy_extras.integrals.slater import MeijerG, expand_meijerg

from ..conftest import load

rc = load("sympy_extras_rs.core")
a = Symbol('a')
t = Symbol('t')
x = Symbol('x')


def outcome(f: Callable[[], object]) -> str:
    try:
        r = f()
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return type(e).__name__
    return 'None' if r is None or str(r) == 'NONE' else str(r)


def _statements() -> list[list[Basic]]:
    return [
        [Abs(arg(-1 / a)) < pi], [a < 0, Abs(arg(-1 / a)) < pi],
        [a > -1, a < 0, or_(Abs(a) > 1, Abs(a) < 1), Abs(arg(-1 / a)) < pi],
        [a < -1, Abs(arg(-1 / a)) < pi], [Abs(-a / 8) > 1, Abs(arg(-a / 8)) < pi],
        [a > 1, a < 0], [cos(a) > 2], [a > 1],
    ]


@pytest.mark.parametrize('i', range(8))
def test_samples_beyond_the_solver(i: int) -> None:
    statements = _statements()[i]
    seed = 'continuation%d' % i
    rs = outcome(lambda: rc.logic_call('conditions', [Symbol('sample_values'), Tuple(a), Tuple(*statements),
                                                      Symbol(seed)]))
    py_values = sample_values([a], statements, random.Random(seed))
    py = 'None' if py_values is None else str(Tuple(*[Tuple(s, v) for s, v in py_values.items()]))
    assert rs == py, statements


@pytest.mark.parametrize('i', range(8))
def test_satisfiable_region(i: int) -> None:
    statements = _statements()[i]
    rs = outcome(lambda: rc.logic_call('conditions', [Symbol('satisfiable_region'), Tuple(a), Tuple(*statements)]))
    assert rs == outcome(lambda: satisfiable_region([a], statements)), statements


def test_g_function_on_the_principal_sheet() -> None:
    half = Rational(1, 2)
    g = MeijerG(Integer(1), [Integer(1)], [Integer(1), 3 * half], [half, Integer(1), Integer(1)], [], -a)

    def python() -> object:
        found = expand_meijerg(g, None)
        return None if found is None else Tuple(found.value, found.condition)
    args = [Symbol('expand'), g.prefactor, Tuple(*g.an), Tuple(*g.ap), Tuple(*g.bm), Tuple(*g.bq), g.z, Tuple()]
    assert outcome(lambda: rc.logic_call('slater', args)) == outcome(python)


@pytest.mark.parametrize('f, cutoff', [
    (1 / (t**2 - a), 'lower'), (2 / (4 * t**2 - a), 'lower'), (1 / (t**2 - a), 'upper'),
    (t / (t**2 - a), 'lower'), (2 / (8 * t**3 - a), 'lower'),
])
def test_marichev_continuation(f: Basic, cutoff: str) -> None:
    def python() -> object:
        found = mellin_integrate(f, t, None, cutoff)
        return None if found is None else Tuple(found.value, found.condition)
    from sympy_extras.core.logic import false
    rs = outcome(lambda: rc.logic_call('marichev', [Symbol('integrate'), f, t, Tuple(), Symbol(cutoff), false]))
    assert rs == outcome(python), (f, cutoff)


@pytest.mark.parametrize('f, lower, upper', [
    (1 / (t**2 - a), Integer(0), Integer(1)), (1 / (t**2 - a), Integer(0), Integer(2)),
    (1 / (t**2 - a), Integer(1), oo), (t / (t**2 - a), Integer(0), Integer(1)),
    (1 / (x**2 - a * x + 1), Integer(0), Integer(1)), (1 / (a * t - 1), Integer(0), Integer(1)),
    (1 / (x**2 - Symbol('p', positive=True)), Integer(0), Integer(1)),
])
def test_definite_integral(f: Basic, lower: Basic, upper: Basic) -> None:
    variable = x if f.has(x) else t
    rs = outcome(lambda: rc.logic_call('definite', [Symbol('integral'), f, variable, lower, upper, Tuple(), Tuple()]))
    if rs == 'SKIP':
        pytest.skip('not ported')
    def norm(r: str) -> str:
        return re.sub(r'\b_?([a-zA-Z]+)(_\d+)?\b', r'\1', r)
    assert norm(rs) == norm(outcome(lambda: definite_integral(f, (variable, lower, upper)))), f
