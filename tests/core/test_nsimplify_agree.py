"""The Rust port of ``nsimplify`` (``sympy_extras.simplify.simplify``:
mpmath's ``identify`` at 30 digits, the reader of its formulas, the
floats of an expression made rational) against the Python one."""
from __future__ import annotations

from typing import Any, Callable

import pytest

from sympy_extras.core import Float, I, Integer, Rational, Symbol, Tuple, false, true
from sympy_extras.core.numbers import pi
from sympy_extras.functions import exp, log, sqrt
from sympy_extras.simplify.simplify import nsimplify

from ..conftest import load

rc = load("sympy_extras_rs.core")
x = Symbol('x')


def outcome(f: Callable[[], Any]) -> str:
    try:
        return str(f())
    except NotImplementedError as e:
        return 'SKIP' if 'not ported' in str(e) else 'NotImplementedError'
    except Exception as e:
        return 'ERROR ' + type(e).__name__


def rust_call(e: Any, constants: tuple[Any, ...] = (), tolerance: Any = None, full: bool = False) -> Any:
    tol = Integer(0) if tolerance is None else Float(tolerance)
    return rc.logic_call('simplify', [Symbol('nsimplify'), e, Tuple(*constants), tol, true if full else false])


#: (expression, constants, tolerance, full)
CASES: list[tuple[Any, tuple[Any, ...], Any, bool]] = [
    (Float(0.5), (), None, False),
    (4/(1 + sqrt(5)), (), None, False),
    (Float(1.414213562373095), (), None, False),
    (Float(0.333333333333333), (), None, False),
    (Float(3.14159265358979)*2, (pi,), None, False),
    (Float(2.718281828459045), (), None, False),
    (Float(1.618033988749895), (), None, False),
    (Float(0.6931471805599453), (), None, False),
    (exp(Integer(1))**2, (), None, False),
    (sqrt(2) + sqrt(3), (), None, False),
    (Rational(3, 7), (), None, False),
    (Float(-0.75), (), None, False),
    (Float(2.5) + Float(1.5)*I, (), None, False),
    ((sqrt(5) - 2)**Rational(1, 3), (sqrt(5),), 1e-30, True),
    (x + Float(0.25), (), None, False),
    (Float(0.1)*x**2 + Float(0.2), (), None, False),
    (Float(1.0000001), (), None, False),
    (Float(3.0), (), None, False),
    (log(Integer(2))*Float(3.0), (), None, False),
    (Float(0.3183098861837907), (pi,), None, False),
    (Float(2.236067977499790), (), 1e-10, False),
    (Float(1.732050807568877), (), None, True),
]


@pytest.mark.parametrize('i', range(len(CASES)))
def test_nsimplify(rust: Any, i: int) -> None:
    e, constants, tolerance, full = CASES[i]
    expected = outcome(lambda: nsimplify(e, constants, tolerance, full))
    got = outcome(lambda: rust_call(e, constants, tolerance, full))
    assert got == expected, (e, constants, tolerance, full)


@pytest.mark.parametrize('seed', range(12))
def test_nsimplify_random(rust: Any, seed: int) -> None:
    """Random rationals, quadratic surds and combinations with pi and E,
    as floats of 15 and 30 digits and as exact numbers."""
    import random
    from sympy_extras.core.numbers import E
    from ..conftest import stable_seed
    rng = random.Random(stable_seed('nsimplify', seed))
    for _ in range(8):
        a, b = Rational(rng.randint(-20, 20), rng.randint(1, 12)), Rational(rng.randint(-9, 9), rng.randint(1, 6))
        kind = rng.choice(['rational', 'surd', 'pi', 'E', 'exact'])
        if kind == 'rational':
            e: Any = a
        elif kind == 'surd':
            e = a + b*sqrt(rng.choice([2, 3, 5, 6, 7]))
        elif kind == 'pi':
            e = a*pi + b
        elif kind == 'E':
            e = a*E
        else:
            e = a + b*sqrt(rng.choice([2, 3, 5]))
        value = e if kind == 'exact' else Float(e.evalf(rng.choice([15, 30])))
        constants: tuple[Any, ...] = (pi,) if kind == 'pi' else (E,) if kind == 'E' else ()
        expected = outcome(lambda: nsimplify(value, constants))
        got = outcome(lambda: rust_call(value, constants))
        assert got == expected, (value, constants)


def test_callers(rust: Any) -> None:
    """The callers of nsimplify which raised not ported or worked around
    it: _simplest_root (definite), equals of surds, the core's limit of an
    expression with floats (made rational first)."""
    from sympy_extras.core import oo
    from sympy_extras.core.limits import limit
    from sympy_extras.integrals.definite import _simplest_root
    for e in [(sqrt(5) - 2)**Rational(1, 3), (2 + sqrt(3))**Rational(1, 3), (sqrt(2) + 1)**Rational(1, 3)*sqrt(3)]:
        got = outcome(lambda: rc.logic_call('simplify', [Symbol('simplest_root'), e]))
        assert got == outcome(lambda: _simplest_root(e)), e
    for a, b in [(sqrt(3) + sqrt(2), sqrt(5 + 2*sqrt(6))), ((2 + sqrt(3))**Rational(1, 3), (sqrt(6) + sqrt(2))**Rational(2, 3)/2),
                 (sqrt(2)*sqrt(3), sqrt(6)), ((sqrt(5) - 2)**Rational(1, 3), (sqrt(5) - 1)/2), (sqrt(2) + 1, sqrt(3))]:
        got = outcome(lambda: rc.logic_call('simplify', [Symbol('equals'), a, b]))
        expected = a.equals(b)
        assert got == ('()' if expected is None else str(expected)), (a, b)
    for e in [Float(0.5)*x/(x + 1), (x**2 + Float(2.5)*x)/(Float(1.5)*x**2), Float(0.25)**x]:
        got = outcome(lambda: rc.logic_call('series', [Symbol('limit'), e, x, oo, Symbol('+')]))
        assert got == outcome(lambda: limit(e, x, oo)), e
