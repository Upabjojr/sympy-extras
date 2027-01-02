"""Batch 40, task B40S (solvers), in the Rust port against the Python:
equations with radicals whose eliminant is free of the unknown or has such a
factor, the values which the conditions of the generic solutions exclude
(``solvers/solveset.py``), rounding functions in residue classes and with
offsets which are not rational (``solvers/inequalities_floor.py``), the
conditions of definition at the pinned value of a parameter
(``assumptions/solve.py``). The Python regression tests
``solvers/tests/test_batch40_B40S.py`` are run with the functions of the port
too: they check membership of sample points independently of the solvers."""
from __future__ import annotations

from typing import Callable, Final, Optional

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import E, Eq, Expr, I, Mod, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.logic import Boolean, to_boolean
from sympy_extras.functions import ceiling, cos, exp, floor, frac, log, sin
from sympy_extras.sets import Complexes, Integers, Reals, Set
from sympy_extras.solvers.inequalities import inequality_set
from sympy_extras.solvers.inequalities_floor import solve_floor_relations
from sympy_extras.solvers.solveset import solveset
from sympy_extras.solvers.tests import test_batch40_B40S as known

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE: Final[Symbol] = Symbol('NONE')
x, a, b, c = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('c')
xr, ar, br = Symbol('x', real=True), Symbol('a', real=True), Symbol('b', real=True)
R = Rational


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _set(found: Basic) -> Set:
    assert isinstance(found, Set), found
    return found


def _text(f: Callable[[], Optional[Basic]]) -> str:
    """The result as text, or the name of the exception."""
    try:
        found = f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__
    return str(NONE if found is None else found)


def _agree(rust: Callable[[], Optional[Basic]], python: Callable[[], Optional[Basic]]) -> None:
    assert _text(rust) == _text(python)


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_solveset(f: Basic, unknown: Symbol, domain: Set, generic: bool = False) -> Set:
    return _set(_call('transcendental', Symbol('solveset'), f, unknown, domain, Symbol('yes' if generic else 'no')))


def rust_inequality_set(formula: Boolean, unknown: Symbol, domain: Set = Reals) -> Set:
    return _set(_call('inequalities', Symbol('set'), formula, unknown, domain))


def rust_solve(f: Expr, unknown: Symbol, domain: Set = Reals) -> Set:
    return _set(_call('assume_solve', Tuple(Eq(f, 0)), Tuple(unknown), Tuple(), domain, to_boolean(False)))


def rust_floor(formula: Boolean, unknown: Symbol) -> Optional[Set]:
    found = _call('inequalities', Symbol('floor'), formula, unknown)
    return None if found == NONE else _set(found)


# ---------------------------------------------------------------------------
# the regression tests of the Python with the port

@pytest.mark.parametrize('name', sorted(n for n in vars(known) if n.startswith('test_')))
def test_known(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known, 'solveset', rust_solveset)
    monkeypatch.setattr(known, 'inequality_set', rust_inequality_set)
    monkeypatch.setattr(known, 'solve', rust_solve)
    vars(known)[name]()


# ---------------------------------------------------------------------------
# the answers of the port against those of the Python

RADICAL: list[Expr] = [
    sqrt(x + a) - sqrt(x), sqrt(x + a) - sqrt(x + b), sqrt(x + a) + sqrt(x), (sqrt(x + a) - sqrt(x))/(x - 1),
    1/sqrt(x + a) - 1/sqrt(x), sqrt(x + a**2 - 1) - sqrt(x), sqrt(x + a) - sqrt(x) - b, a*sqrt(x) - 2*a,
    sqrt(x + a) - sqrt(x) + a*b, x - a*sqrt(x) - 2*a**2, b*sqrt(x) + a*sqrt(x + 1) - 1, a*sqrt(x) + b,
    sqrt(2)*sqrt(c) - sqrt(2*c*x**2 - 2*c*x)/(x - 1), sqrt(x) - a*x - 1, sqrt(x + ar) - sqrt(x + br),
    a*sqrt(-x) + sqrt(x) - 1, sqrt(x + a**3 - 2) - sqrt(x), sqrt(x + a*b - 1) - sqrt(x),
]


@pytest.mark.parametrize('domain', [Reals, Complexes], ids=str)
@pytest.mark.parametrize('e', RADICAL, ids=str)
def test_radical_equations(e: Expr, domain: Set) -> None:
    for generic in (False, True):
        _agree(lambda: rust_solveset(e, x, domain, generic), lambda: solveset(e, x, domain, generic=generic))


ROUNDING: list[Boolean] = [
    Eq(floor(sin(xr)), 0), Eq(floor(xr**2), 1), Eq(sin(floor(xr)), 0), Eq(frac(xr), R(1, 2)), Eq(Mod(xr, 3), 1),
    Eq(ceiling(xr) + floor(xr), 3), sin(pi*floor(xr)/2) > 0, cos(pi*floor(xr)/3) > R(1, 3),
    cos(pi*ceiling(xr)/2) > 0, sin(pi*floor(R(1, 2) - xr/2)/2) >= 0, sin(pi*floor(xr**2)/2) > 0,
    Mod(floor(xr), 400) < 3, Mod(xr + 1, pi) < 1, Mod(xr - 1, pi) < 1, frac(xr + sqrt(2)) < R(1, 2),
    Mod(xr + 4, pi) < 1, Mod(xr + 1, pi) + Mod(xr + 1, 2*pi) > 3, Mod(xr + pi, 2*pi) < 1,
    floor(xr + sqrt(2)) > 2, frac(xr + E) + frac(xr) > 1, floor(pi*xr + E) < 3, sin(floor(xr)) > 0,
    Mod(xr**2, 1) < R(1, 2),
]


@pytest.mark.parametrize('formula', ROUNDING, ids=str)
def test_rounding_functions(formula: Boolean) -> None:
    _agree(lambda: rust_inequality_set(formula, xr), lambda: inequality_set(formula, xr))
    _agree(lambda: rust_solveset(formula, xr, Reals), lambda: solveset(formula, xr, Reals))
    _agree(lambda: rust_floor(formula, xr), lambda: solve_floor_relations(formula, xr))


def test_rounding_functions_over_the_integers() -> None:
    n = Symbol('n', integer=True)
    formula = sin(pi*n/2) > 0
    _agree(lambda: rust_inequality_set(formula, n, Integers), lambda: inequality_set(formula, n, Integers))


PINNED: list[Expr] = [
    ar*sqrt(xr), ar*log(xr), ar*sqrt(xr) - 2*ar, ar*log(xr - br), ar*xr + ar*log(xr) - ar, ar*sqrt(xr) + ar*xr,
    ar*exp(xr) - br*exp(-xr), ar*log(xr) - br, ar*sqrt(xr) - br, ar*xr*log(ar), ar*xr/(xr - 1),
    ar*sqrt(xr - 1) - ar*br,
]


@pytest.mark.parametrize('e', PINNED, ids=str)
def test_definitions_at_a_pinned_value(e: Expr) -> None:
    _agree(lambda: rust_solve(e, xr), lambda: solve(Eq(e, 0), xr, domain=Reals))


def test_undefined_points_of_the_cases() -> None:
    # every x >= 0 at a = 0 (every real x before batch 40)
    found = rust_solve(ar*sqrt(xr), xr)
    at = found.subs(ar, 0)
    assert isinstance(at, Set)
    assert at.contains(R(4)) == to_boolean(True) and at.contains(R(-4)) == to_boolean(False)
    assert at == _set(solve(Eq(ar*sqrt(xr), 0), xr, domain=Reals).subs(ar, 0))
    assert rust_solveset(sqrt(x + a) - sqrt(x), x, Complexes).subs(a, I) == \
        solveset(sqrt(x + a) - sqrt(x), x, Complexes).subs(a, I)
