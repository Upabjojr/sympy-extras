"""Systems of Diophantine equations and inequalities, sums of powers,
Ramanujan-Nagell equations and exponential Diophantine equations in the Rust
port: the Python regression tests of the round (``solvers/tests/
test_diophantine_systems.py``, ``test_diophantine_exponential.py``,
``test_exponential_diophantine.py``, ``assumptions/tests/
test_solve_native.py``) run on the port, and its answers against those of the
Python, written the same."""
from __future__ import annotations

import importlib
import random
from fractions import Fraction
from typing import Any, Callable, Optional, Sequence

import pytest

from sympy_extras.assumptions.solve import solve
from sympy_extras.core import Eq, Integer, Ne, Rational, Symbol, Tuple, false, true
from sympy_extras.core.basic import Basic
from sympy_extras.sets import Integers, Naturals, Naturals0
from sympy_extras.sets.sets import Set
from sympy_extras.solvers import diophantine_exponential, diophantine_systems, exponential_diophantine
from sympy_extras.solvers.diophantine_systems import IntegerFamily

from ..conftest import load, stable_seed

rc = load('sympy_extras_rs.core')
NONE = Symbol('NONE')
x, y, z, w, a, b, c = (Symbol(name) for name in 'x y z w a b c'.split())
X, Y, Z = (Symbol(name, integer=True) for name in 'XYZ')
F = Fraction


def _call(op: str, *args: Basic) -> Any:
    return rc.logic_call('diophantine_systems', [Symbol(op), *args])


def _symbols(symbols: Optional[Sequence[Basic]]) -> Basic:
    return NONE if symbols is None else Tuple(*symbols)


def _families(found: Any) -> list[IntegerFamily]:
    return [IntegerFamily(tuple(f.args[0].args), tuple(f.args[1].args), f.args[2] == true) for f in found.args]


def _system(equations: Sequence[Any], symbols: Optional[Sequence[Basic]] = None) -> list[IntegerFamily]:
    return _families(_call('system', Tuple(*equations), _symbols(symbols)))


def _points(constraints: Sequence[Any], symbols: Optional[Sequence[Basic]] = None) -> list[Any]:
    return [tuple(p.args) for p in _call('points', Tuple(*constraints), _symbols(symbols)).args]


def _unsupported(e: Any, unknowns: Sequence[Basic]) -> Optional[set[Any]]:
    found = _call('unsupported', e, Tuple(*unknowns))
    return None if found == NONE else {tuple(s.args) for s in found.args}


def _cases(equations: Sequence[Any], symbols: Sequence[Basic], integers: Sequence[Basic] = ()) -> list[Any]:
    found = _call('cases', Tuple(*equations), Tuple(*symbols), Tuple(*integers))
    return [(case.args[0], _families(case.args[1])) for case in found.args]


def _set(statements: Sequence[Any], symbols: Sequence[Basic]) -> Any:
    return _call('set', Tuple(*statements), Tuple(*symbols))


def _exponential(e: Any, unknowns: Sequence[Basic]) -> set[Any]:
    return {tuple(s.args) for s in _call('exponential', e, Tuple(*unknowns)).args}


def _has_exponential(e: Any, unknowns: Sequence[Basic]) -> bool:
    return bool(_call('has_exponential', e, Tuple(*unknowns)) == true)


def _solve(statements: Any, unknowns: Sequence[Basic], assumptions: Any = None, domain: Optional[Basic] = None) -> Any:
    items = list(statements) if isinstance(statements, (list, tuple)) else [statements]
    given = [] if assumptions is None else [assumptions]
    return rc.logic_call('assume_solve', [Tuple(*items), Tuple(*unknowns), Tuple(*given),
                                          NONE if domain is None else domain, false, Symbol('formula')])


def _diophantine(e: Any) -> set[Any]:
    """``diophantine`` for an exponential equation or one without a solver,
    through the functions of this area."""
    unknowns = sorted(e.free_symbols, key=str)
    if _has_exponential(e, unknowns):
        return _exponential(e, unknowns)
    found = _unsupported(e, unknowns)
    if found is None:
        raise NotImplementedError(e)
    return found


def _outcome(f: Callable[[], Any]) -> str:
    """The answer as text, or the exception with its message."""
    try:
        found = f()
    except (ValueError, TypeError, NotImplementedError, ArithmeticError) as error:
        assert 'not ported' not in str(error), error
        return f'{type(error).__name__}: {error}'
    if isinstance(found, (set, frozenset)):
        return str(sorted(map(str, found)))
    return str(found)


def _agree(rust: Callable[[], Any], python: Callable[[], Any]) -> str:
    text = _outcome(rust)
    assert text == _outcome(python)
    return text


# ---------------------------------------------------------------------------
# the Python regression tests on the port

SYSTEMS: dict[str, Any] = {
    'diophantine_system': _system, 'integer_points': _points, 'integer_solution_set': _set,
    'linear_system_cases': _cases, 'solve_unsupported_equation': _unsupported, 'solve': _solve,
    'diophantine': _diophantine}
EXPONENTIAL: dict[str, Any] = {
    'diophantine': _diophantine, 'diop_exponential': _exponential, 'has_exponential': _has_exponential}
POWERS: list[str] = ['power_sum_solutions', 'ramanujan_nagell']


def _tests(module: str) -> list[str]:
    return [name for name in dir(importlib.import_module(module)) if name.startswith('test_')]


PLACE = 'sympy_extras.solvers.tests.'
NATIVE = 'sympy_extras.assumptions.tests.test_solve_native'


@pytest.mark.parametrize('name', _tests(PLACE + 'test_diophantine_systems'))
def test_known_systems(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(PLACE + 'test_diophantine_systems')
    for place, function in SYSTEMS.items():
        assert hasattr(known, place), place
        monkeypatch.setattr(known, place, function)
    getattr(known, name)()


@pytest.mark.parametrize('name', _tests(PLACE + 'test_diophantine_exponential'))
def test_known_exponential_equations(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(PLACE + 'test_diophantine_exponential')
    for place, function in EXPONENTIAL.items():
        assert hasattr(known, place), place
        monkeypatch.setattr(known, place, function)
    getattr(known, name)()


@pytest.mark.parametrize('name', [
    'test_power_sums_known', 'test_power_sums_against_search', 'test_power_sums_negative_exponents',
    'test_power_sums_families', 'test_power_sums_two_terms_and_one_unknown', 'test_ramanujan_nagell_against_search'])
def test_known_sums_of_powers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(PLACE + 'test_exponential_diophantine')
    port = load('sympy_extras_rs.solvers.exponential_diophantine')
    for place in POWERS:
        monkeypatch.setattr(known, place, getattr(port, place))
    getattr(known, name)()


def test_known_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module(NATIVE)
    monkeypatch.setattr(known, 'solve', _solve)
    known.test_integer_linear_equation_with_two_parameters()


# ---------------------------------------------------------------------------
# the answers of the port against those of the Python

STATEMENTS: list[tuple[list[Any], list[Symbol]]] = [
    ([x*y*z - 6, x + y + z - 6], [x, y, z]),
    ([x**2 + y**2 - z**2, x + y - z + 4], [x, y, z]),
    ([x*y - z, x + y - z - 1], [x, y, z]),
    ([x + y - 2*z, x*y - z**2], [x, y, z]),
    ([x - y - 1, x*z - y*z - z], [x, y, z]),
    ([(x - y)*(x + y - 2), x + 2*y - z], [x, y, z]),
    ([x**2 + 2*x - y**2 - 3, x + y - 2*z], [x, y, z]),
    ([x - 3*y - 1, x > 0], [x, y]),
    ([x + y + z - 6, x - y - 2, x > 0], [x, y, z]),
    ([x**2 - 2*y**2 - 1, x > 0], [x, y]),
    ([x + y + z, x > y], [x, y, z]),
    ([x**2*y - 12], [x, y]),
    ([2*x*y - 3], [x, y]),
    ([Ne(x, 2), x**2 - 4], [x]),
    ([x + y - 3], [x, y, z]),
    ([x**Rational(1, 2) - y], [x, y]),
    ([a*x + y], [x, y]),
    ([x > y], [y, x]),
    ([x/2 + y/3 - 1], [x, y]),
    ([x - 1, x**2 - 1], [x]), ([x**2 - 1, x**3 - x], [x]),
]


@pytest.mark.parametrize('index', range(len(STATEMENTS)))
def test_systems_agree(index: int) -> None:
    statements, unknowns = STATEMENTS[index]
    _agree(lambda: _system(statements, unknowns),
           lambda: diophantine_systems.diophantine_system(statements, unknowns))
    _agree(lambda: _set(statements, unknowns),
           lambda: diophantine_systems.integer_solution_set(statements, unknowns))


def test_flags_agree() -> None:
    p, n, e = Symbol('p', positive=True), Symbol('n', nonpositive=True), Symbol('e', even=True)
    systems: list[tuple[list[Any], list[Symbol]]] = [([p*n + 6], [p, n]), ([n + p - 2, p - 3 <= 0], [n, p]),
                                                     ([e + x - 3], [e, x]), ([p - n - 1], [p, n])]
    for statements, unknowns in systems:
        _agree(lambda: _system(statements, unknowns),
               lambda: diophantine_systems.diophantine_system(statements, unknowns))


def test_integer_points_agree() -> None:
    sets: list[list[Any]] = [
        [x**2 + 3*y**2 <= 13, x*y >= 2], [x**2 + y**2 < 0], [x**2 + y**2 < 1], [x**2 - 2*y**2 < 1], [x > y],
        [Eq(x**4 + y**4 + x*y, 19)], [x**2 + x*y + y**2 <= 7, Ne(x, y)]]
    for constraints in sets:
        _agree(lambda: _points(constraints, [x, y]),
               lambda: diophantine_systems.integer_points(constraints, [x, y]))


def test_linear_cases_agree() -> None:
    cases: list[tuple[list[Any], list[Symbol], list[Symbol]]] = [
        ([Eq(6*x + 10*y, c)], [x, y], []), ([x + y - a, x - y - b, x + 2*y + 3*z - c], [x, y, z], []),
        ([a*x + b*y - c], [x, y], []), ([(a + 1)*x + y - c], [x, y], []), ([(a + 1)*x + y - c], [x, y], [a, c]),
        ([x/2 + y/3 - c, x - z], [x, y, z], []), ([2*x - 3], [x], []), ([x + y - a, x + y - b], [x, y], []),
        ([a*x - 1, b*y - 1], [x, y], []), ([x**2 - a], [x], []), ([x < a], [x], [])]
    for equations, unknowns, integers in cases:
        _agree(lambda: _cases(equations, unknowns, integers),
               lambda: diophantine_systems.linear_system_cases(equations, unknowns, integers))


def test_solve_agrees() -> None:
    m, n = Symbol('m', integer=True), Symbol('n', integer=True, positive=True)
    problems: list[tuple[list[Any], list[Symbol], Any, Optional[Set]]] = [
        ([x**2 + y**2 - 25], [x, y], None, Naturals), ([x*y*z - 6], [x, y, z], None, Integers),
        ([x + y + z - 5], [x, y, z], None, Naturals0), ([x**2 - 2*y**2 - 1], [x, y], None, Integers),
        ([x**2 + 3*y**2 <= 13, x*y >= 2], [x, y], None, Integers), ([2*x + 4*y - c], [x, y], None, Integers),
        ([3*x + 5*y - 7], [x, y], None, Integers), ([x > y], [x, y], None, Integers),
        ([Eq(-3*x + z, 3)], [x, y, z], x >= -3, Integers), ([m*n - 6], [m, n], None, None),
        ([a*x + 2*y - c], [x, y], None, Integers)]
    for statements, unknowns, given, domain in problems:
        _agree(lambda: _solve(statements, unknowns, given, domain),
               lambda: solve(statements, unknowns, given, domain=domain))


def test_exponential_equations_agree() -> None:
    equations: list[Any] = [
        2**X + 3**Y - 5**Z, 3**X - 2**Y - 1, 2**X + 2**Y - 2**Z, 2**X + 4**Y - 8**Z, 2**X*3**Y - 6, 2**X - X**2,
        (-2)**X - 4, 2**X + 3 - Y**2, X**2 + 7 - 2**Y, 5*Y - 2**X - 3, Y**2 - 2**X, Y**3 - 8**X, Y**3 - 2**X + 1,
        X**2 + 2**Y - Z**2, X**2 + 3*X*Z + 2*Z**2 - 2**Y, (X + Z)**2 - 4**Y, X**2 + Z**2 - 2**Y, X**2 - Z**2 - 6**Y,
        X**2 + Y, 2**(X**2) - Y, (-1)**X + 2**Y - 3,
        # the base is 1 after the split by the parity; powers of the split unknown
        (-1)**X + Y**2 - 1, (-1)**X - 1, (-1)**X*Y - 3, (-2)**X - X**2, (-1)**X + 2**Y - Z**2 - 1,
        (-1)**X*Z**2 + 2**Y - Z**2, (-1)**X + Y**2 - Z**2 - 4]
    for e in equations:
        unknowns = sorted(e.free_symbols, key=str)
        assert _has_exponential(e, unknowns) == diophantine_exponential.has_exponential(e, unknowns), e
        _agree(lambda: _exponential(e, unknowns), lambda: diophantine_exponential.diop_exponential(e, unknowns))


@pytest.mark.parametrize('seed', range(6))
def test_sums_of_powers_agree(seed: int) -> None:
    port = load('sympy_extras_rs.solvers.exponential_diophantine')
    rng = random.Random(stable_seed('sums of powers', seed))
    for _ in range(4):
        size = rng.choice([1, 2, 3, 3])
        terms = []
        for i in range(3):
            bases = [F(1)]*size
            bases[min(i, size - 1)] = F(rng.choice([2, 3, 4, 5, 6, 7, 10, 12]))
            terms.append((F(rng.choice([1, 1, 2, -1, -1, 3]), rng.choice([1, 1, 2])), tuple(bases)))
        bounds = [rng.choice([(None, None), (None, None), (0, None), (None, 0), (-2, 5)]) for _ in range(size)]
        _agree(lambda: _sorted_answer(port.power_sum_solutions(terms, bounds)),
               lambda: _sorted_answer(exponential_diophantine.power_sum_solutions(terms, bounds)))


def _sorted_answer(found: Any) -> str:
    points, families = found
    return f'{sorted(points)} {families}'


def test_ramanujan_nagell_agrees() -> None:
    port = load('sympy_extras_rs.solvers.exponential_diophantine')
    for D, K, c_ in [(7, 1, 2), (-17, 1, 2), (2, 1, 3), (-9, 1, 2), (5, 3, 2), (-1, 2, 3), (28, 4, 2), (0, 1, 2),
                     (7, 1, 1), (-10**12 - 39, 1, 7)]:
        _agree(lambda: port.ramanujan_nagell(D, K, c_), lambda: exponential_diophantine.ramanujan_nagell(D, K, c_))
