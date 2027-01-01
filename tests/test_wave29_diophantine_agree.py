"""The solvers round in the Rust port against the Python: Diophantine curves,
Thue equations and systems (task DC), exponential equations (task DE) and the
quaternary cones (task DQ), on the inputs of the regression tests
``solvers/tests/test_solvers_round_DC.py``, ``test_solvers_round_DE.py``,
``test_solvers_round_DQ.py`` and of the changed cases of
``test_diophantine.py`` and ``test_diophantine_exponential.py``. The Python
tests, which check the answers by substitution and against a search in a box,
are run with the functions of the port too."""
from __future__ import annotations

from typing import Callable, Final, Iterable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Integer, Symbol, Tuple, expand, true
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.solvers import diophantine_curves as curves
from sympy_extras.solvers import diophantine_systems as systems
from sympy_extras.solvers import thue_equation
from sympy_extras.solvers.diophantine import diop_general_pythagorean, diop_solve, diophantine
from sympy_extras.solvers.diophantine_systems import IntegerFamily, diophantine_system
from sympy_extras.solvers.tests import test_diophantine as known_diophantine
from sympy_extras.solvers.tests import test_solvers_round_DC as known_curves
from sympy_extras.solvers.tests import test_solvers_round_DE as known_powers
from sympy_extras.solvers.tests import test_solvers_round_DQ as known_quadrics
from sympy_extras.solvers.thue_equation import thue

from .conftest import load

rc = load("sympy_extras_rs.core")
NONE: Final[Symbol] = Symbol('NONE')
w, x, y, z, n = (Symbol(name, integer=True) for name in 'wxyzn')
xn, yn, zn = (Symbol(name, integer=True, nonnegative=True) for name in 'xyz')

Solutions = set[tuple[Expr, ...]]
Points = list[tuple[int, int]]


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _rows(found: Basic) -> list[tuple[Expr, ...]]:
    return [tuple(as_expr(v) for v in row.args) for row in found.args]


def _integers(row: Iterable[Basic]) -> tuple[int, ...]:
    result: list[int] = []
    for v in row:
        assert isinstance(v, Integer), v
        result.append(v.p)
    return tuple(result)


def _pairs(found: Basic) -> Points:
    return [(u, v) for u, v in (_integers(row.args) for row in found.args)]


def _optional(symbols: Optional[Sequence[Basic]]) -> Basic:
    return NONE if symbols is None else Tuple(*symbols)


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_diophantine(eq: Expr, param: Optional[Symbol] = None, syms: Optional[Sequence[Symbol]] = None,
                     permute: bool = False) -> Solutions:
    found = _rows(_call('diophantine', Symbol('diophantine'), eq, NONE if param is None else param, _optional(syms),
                        Integer(int(permute))))
    assert len(set(found)) == len(found)
    return set(found)


def rust_diop_solve(eq: Expr, param: Optional[Symbol] = None) -> Solutions:
    return set(_rows(_call('diophantine', Symbol('diop_solve'), eq, NONE if param is None else param)))


def rust_general_pythagorean(eq: Expr, param: Optional[Symbol] = None) -> tuple[Expr, ...]:
    found = _call('diophantine', Symbol('diop_general_pythagorean'), eq, NONE if param is None else param)
    return tuple(as_expr(v) for v in found.args)


def rust_thue(form: Expr, m: Union[int, Integer], u: Symbol, v: Symbol) -> Points:
    return _pairs(_call('thue', form, Integer(int(m)), u, v))


def rust_system(equations: Sequence[Basic], symbols: Optional[Sequence[Basic]] = None) -> list[IntegerFamily]:
    result: list[IntegerFamily] = []
    for family in _call('diophantine_systems', Symbol('system'), Tuple(*equations), _optional(symbols)).args:
        values, parameters, exact = family.args
        names: list[Symbol] = []
        for p in parameters.args:
            assert isinstance(p, Symbol)
            names.append(p)
        result.append(IntegerFamily(tuple(as_expr(v) for v in values.args), tuple(names), exact == true))
    return result


def rust_mordell(k: int) -> Points:
    return _pairs(_call('diophantine', Symbol('mordell'), Integer(k)))


def rust_even_quartic_points(a: int, b: int, c: int) -> Optional[Points]:
    found = _call('diophantine', Symbol('even_quartic_points'), Integer(a), Integer(b), Integer(c))
    return None if found == NONE else _pairs(found)


def rust_roots_mod(g: Sequence[int], q: int) -> list[int]:
    row = Tuple(*[Integer(c) for c in g])
    return list(_integers(_call('diophantine', Symbol('thue_roots_mod'), row, Integer(q)).args))


# ---------------------------------------------------------------------------
# the regression tests of the Python on the port

def _checks(names: Iterable[str]) -> list[str]:
    return [name for name in names if name.startswith('test_')]


@pytest.mark.parametrize('name', _checks(vars(known_curves)))
def test_known_curves(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_curves, 'diophantine', rust_diophantine)
    monkeypatch.setattr(known_curves, 'thue', rust_thue)
    # (imported by the tests themselves)
    monkeypatch.setattr(curves, 'mordell', rust_mordell)
    monkeypatch.setattr(curves, '_even_quartic_points', rust_even_quartic_points)
    monkeypatch.setattr(thue_equation, '_roots_mod', rust_roots_mod)
    monkeypatch.setattr(systems, 'diophantine_system', rust_system)
    vars(known_curves)[name]()


@pytest.mark.parametrize('name', _checks(vars(known_powers)))
def test_known_powers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_powers, 'diophantine', rust_diophantine)
    vars(known_powers)[name]()


#: the tests of DQ with parameters: their cases are in QUADRICS below
PLAIN_QUADRICS: list[str] = [
    'test_pythagorean_quadruples_are_complete', 'test_xy_equals_zw_is_one_family', 'test_shifted_quaternary_cones',
    'test_anisotropic_quaternary_cone', 'test_general_pythagorean_in_five_unknowns_is_refused']


@pytest.mark.parametrize('name', PLAIN_QUADRICS)
def test_known_quadrics(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_quadrics, 'diophantine', rust_diophantine)
    monkeypatch.setattr(known_quadrics, 'diop_solve', rust_diop_solve)
    monkeypatch.setattr(known_quadrics, 'diop_general_pythagorean', rust_general_pythagorean)
    vars(known_quadrics)[name]()


def test_known_assumptions_on_families(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_diophantine, 'diophantine', rust_diophantine)
    known_diophantine.test_assumptions_on_projective_families()


# ---------------------------------------------------------------------------
# the answers of the port against those of the Python

def _outcome(f: Callable[[], object]) -> object:
    """The result, or the name of the exception."""
    try:
        return f()
    except Exception as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _text(f: Callable[[], Solutions]) -> object:
    """The solutions as sorted texts, which compares the names and the
    assumptions of the parameters by the first only."""
    found = _outcome(f)
    return sorted(map(str, found)) if isinstance(found, set) else found


QUADRICS: list[Expr] = [
    x**2 + y**2 + z**2 - w**2, x*y - z*w, x**2 + y**2 - z**2 - w**2, x**2 - 2*y**2 - z**2 + 2*w**2,
    3*w**2 - 3*w*y - 3*x*z + y*z, 2*x**2 + 2*y**2 - 2*z**2 - 2*w**2, x**2 + y**2 + z**2 - 2*w**2,
    x**2 + x*y + y**2 + z**2 - w**2, x**2 + 2*y**2 + z**2 - w**2, x**2 + y**2 + 4*z**2 - w**2,
    x**2 + y**2 - z**2 - w**2 + 2*x - 2*z, x**2 + x + y**2 + y - z**2 - z - w**2 - w,
    x**2 + y**2 + z**2 - 5*w**2, x**2 + y**2 + 2*z**2 - 5*w**2,
    x**2 - w*x - 2*w*y - 2*w**2 - 2*y**2 - 3*z**2, x**2 + 2*x + 1 + y**2 + 5*z**2 - w**2,
    x**2 + y**2 + z**2 - 7*w**2, x**2 + 4*y**2 + 9*z**2 - w**2, 4*x**2 + y**2 + z**2 - w**2,
    x**2 + 5*y**2 - z*w, x**2 - 10*y**2 - z*w, x**2 + 23*y**2 - z**2 + w*z,
]


@pytest.mark.parametrize('index', range(len(QUADRICS)))
def test_quaternary_cones_agree(index: int) -> None:
    eq = QUADRICS[index]
    assert _text(lambda: rust_diophantine(eq)) == _text(lambda: diophantine(eq))


def test_general_pythagorean_agree() -> None:
    v = Symbol('v', integer=True)
    eq = w**2 + x**2 + y**2 + z**2 - v**2
    assert _text(lambda: rust_diophantine(eq)) == _text(lambda: diophantine(eq)) == 'NotImplementedError'
    assert _text(lambda: rust_diop_solve(eq)) == _text(lambda: diop_solve(eq)) == 'NotImplementedError'
    assert str(rust_general_pythagorean(eq)) == str(diop_general_pythagorean(eq))
    negative = Symbol('w', integer=True, negative=True)
    eq = x**2 + y**2 + z**2 - negative**2
    assert _text(lambda: rust_diophantine(eq)) == _text(lambda: diophantine(eq))


CURVES: list[Expr] = [
    y**2 - x**3 - x**2, y**2 - (x - 1)**2*(x + 1), y**2 - x**3 + 2*x**2, y**2 - (x + 1)**2*(x + 4),
    x**2 - y**2*(y - 1), y**2 - x**3, x**2*y - x - y, x*y**2 + x + y, (x**2 + 3)*y - x**3 - 5,
    (x**3 - 2)*y - x**2 - 7, 3*y - x**3 - x, x**2*y**2 - x**2 - y**2, (x**2 - 4)*y**2 + x*y - 6,
    y**2 - x**3 + x, y**2 - x*(x + 1)*(x + 2), x**2 - y**3 - y, y**2 - x**3 + 2*x - 1, y**2 - x**3 - x,
    y**2 - x**3 - x - 1, y**2 - 4*(x + 1)**4*(x**2 + 3), 2*y**2 - x**3 - x**2, x**2*(x**2 + 1) - y**2,
    x**2*(2*x**2 + 1) - y**2, x*y - x**3 + x**2,
]


@pytest.mark.parametrize('index', range(len(CURVES)))
def test_curves_agree(index: int) -> None:
    eq = expand(CURVES[index])
    assert _text(lambda: rust_diophantine(eq)) == _text(lambda: diophantine(eq))


def test_even_quartics_agree() -> None:
    # the squares A are refused before, the perfect powers B**2 = 4*A*C and C = 0 give None
    for a, b, c in ((11, 4, 1), (2, 0, -1), (3, 1, -3), (2, 4, 2), (5, 0, 0), (2, 3, 4)):
        expected = _outcome(lambda: curves._even_quartic_points(a, b, c))
        assert _outcome(lambda: rust_even_quartic_points(a, b, c)) == expected


def test_thue_agree() -> None:
    forms: list[tuple[Expr, list[int]]] = [
        (x**3 - 3*x*y**2 - y**3, [1, 3, -3, 9, 17]), (x**3 - 3*x**2*y - 6*x*y**2 - y**3, [1, 37]),
        (x**4 - 10*x**2*y**2 + y**4, [1, -2]), (x**4 - 4*x**2*y**2 + y**4, [1, -2]), (x**3 - 2*y**3, [1, 6]),
    ]
    for form, values in forms:
        for m in values:
            assert _outcome(lambda: rust_thue(form, m, x, y)) == _outcome(lambda: thue(form, m, x, y)), (form, m)


def test_roots_modulo_a_prime_agree() -> None:
    for g, q in (([1, 0, 0, 0, 0, -2], 5), ([1, 0, -3, 2], 5), ([1, 0, 0, -1], 7), ([1, 0, -1], 2), ([1, 1, 0, 1], 11)):
        assert rust_roots_mod(g, q) == thue_equation._roots_mod(g, q)


POWERS: list[tuple[Expr, tuple[Symbol, ...]]] = [
    (2**x + 3**z - y**2, (x, y, z)), (2**x + 5**z - y**2, (x, y, z)), (3**xn - 2**zn - y**2, (xn, y, zn)),
    (3**x + 4**z - y**2, (x, y, z)), (2**x*3**z + 1 - y**2, (x, y, z)), (3**x + 3**z - y**2, (x, y, z)),
    (2**x*3**z - y**2, (x, y, z)), (y - 2**x - 3**z, (x, y, z)), (3*y - 2**x - 5**z - 1, (x, y, z)),
    (y**2 - 2**n - 3**n, (n, y)), (10**x + 5**z - 2 - y**2, (x, y, z)), (1 + 2**n + 2*4**n - y**2, (n, y)),
    (2**xn + 2**zn - y**2, (xn, y, zn)), (2**x + 2**z - y**2, (x, y, z)), (x**2 + y**2 - 2**n, (x, y, n)),
    (x**2 + y**2 - 3**n, (x, y, n)), (x**2 + x*y + y**2 - 3**n, (x, y, n)), (x**2 + y**2 - 18*2**n, (x, y, n)),
    (x**2 + y**2 - 5**n, (x, y, n)), (x**2 + z**2 - 5**n, (x, z, n)), (x**2 - z**2 - 6**n, (x, z, n)),
    (2**x - y**2 - 7, (x, y)), (y**2 + y - 2**x - 2**z, (x, y, z)), (xn**2 + yn**2 - 2**zn, (xn, yn, zn)),
]


@pytest.mark.parametrize('index', range(len(POWERS)))
def test_powers_agree(index: int) -> None:
    eq, unknowns = POWERS[index]
    assert _text(lambda: rust_diophantine(eq, syms=unknowns)) == _text(lambda: diophantine(eq, syms=unknowns))


def test_systems_agree() -> None:
    statements: list[tuple[list[Expr], list[Symbol]]] = [
        ([x**2 + y**2 - 2*z**2, x + y - 2*z], [x, y, z]), ([x*y - z**2, x + y - 2*z], [x, y, z]),
        ([x**2 + y**2 + z**2 - w**2, x + y + z - w], [x, y, z, w]), ([x**2 + y**2 + z**2 - w**2], [x, y, z, w]),
        ([y**2 - x**3 - x**2, z - x], [x, y, z]),
    ]
    for equations, unknowns in statements:
        found = _outcome(lambda: list(map(str, rust_system(equations, unknowns))))
        assert found == _outcome(lambda: list(map(str, diophantine_system(equations, unknowns)))), equations
