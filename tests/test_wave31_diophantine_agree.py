"""The gaps round in the Rust port against the Python: Thue equations by the
ideals of a given index and the tubes of the exponents (task DT), two
cancelling pairs of powers, Størmer's equation with three primes and norm forms
equal to a power of a split prime (task DX). The regression tests of the Python,
``solvers/tests/test_gaps_DT.py`` and ``test_gaps_DX.py``, which check the
answers by substitution and against a search in a box, are run with the
functions of the port, and the answers are compared with those of the Python."""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Callable, Final, Iterable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.solvers import exponential_diophantine, thue_equation
from sympy_extras.solvers.diophantine import diophantine
from sympy_extras.solvers.tests import test_gaps_DT as known_thue
from sympy_extras.solvers.tests import test_gaps_DX as known_powers
from sympy_extras.solvers.thue_equation import OrderElement, _Order, at_precision, thue, units_of_order

from .conftest import load, stable_seed

rc = load('sympy_extras_rs.core')
port = load('sympy_extras_rs.solvers.exponential_diophantine')
NONE: Final[Symbol] = Symbol('NONE')
w, x, y, z, n = (Symbol(name, integer=True) for name in 'wxyzn')
wn, xn, yn, zn = (Symbol(name, integer=True, nonnegative=True) for name in 'wxyz')
n_positive = Symbol('n', integer=True, positive=True)

Solutions = set[tuple[Expr, ...]]
Points = list[tuple[int, int]]
Ideals = list[list[list[int]]]
Bounds = tuple[Optional[int], Optional[int]]


def _call(name: str, *args: Basic) -> Basic:
    """A function of ``logic_call`` of the port."""
    found = rc.logic_call(name, list(args))
    assert isinstance(found, Basic)
    return found


def _diophantine(name: str, *args: Basic) -> Basic:
    return _call('diophantine', Symbol(name), *args)


def _row(values: Iterable[int]) -> Tuple:
    return Tuple(*[Integer(v) for v in values])


def _matrix(rows: Iterable[Sequence[int]]) -> Tuple:
    return Tuple(*[_row(row) for row in rows])


def _integers(row: Basic) -> tuple[int, ...]:
    result: list[int] = []
    for v in row.args:
        assert isinstance(v, Integer), v
        result.append(v.p)
    return tuple(result)


def _integer_rows(found: Basic) -> list[tuple[int, ...]]:
    return [_integers(row) for row in found.args]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python

def rust_diophantine(eq: Expr, param: Optional[Symbol] = None, syms: Optional[Sequence[Symbol]] = None,
                     permute: bool = False) -> Solutions:
    found = _diophantine('diophantine', eq, NONE if param is None else param,
                         NONE if syms is None else Tuple(*syms), Integer(int(permute)))
    rows = [tuple(as_expr(v) for v in row.args) for row in found.args]
    assert len(set(rows)) == len(rows)
    return set(rows)


def rust_thue(form: Expr, m: int, u: Symbol, v: Symbol) -> Points:
    return [(a, b) for a, b in _integer_rows(_call('thue', form, Integer(m), u, v))]


class RustThueEquation:
    """``ThueEquation`` of the port (the solutions only)."""

    def __init__(self, coefficients: Sequence[int], m: int) -> None:
        self.coefficients: Final = list(coefficients)
        self.m: Final = m

    def solve(self) -> Points:
        found = _diophantine('thue_coefficients', _row(self.coefficients), Integer(self.m))
        return [(a, b) for a, b in _integer_rows(found)]


def rust_units_of_order(g: Sequence[int]) -> tuple[list[OrderElement], list[OrderElement]]:
    units, torsion = _call('thue_units', _row(g)).args
    return _integer_rows(units), _integer_rows(torsion)


def rust_elements_of_norm(g: Sequence[int], norm: int, units: Sequence[OrderElement]) -> list[OrderElement]:
    return _integer_rows(_call('thue_norm', _row(g), Integer(norm), _matrix(units)))


def rust_ideals_of_index(order: _Order, N: int) -> Optional[Ideals]:
    found = _diophantine('thue_ideals', _row(order.g), Integer(N))
    if found == NONE:
        return None
    return [[list(row) for row in _integer_rows(ideal)] for ideal in found.args]


def rust_lattice(rows: Iterable[Sequence[int]], modulus: int, size: int) -> list[list[int]]:
    return [list(row) for row in _integer_rows(_diophantine('thue_lattice', _matrix(rows), Integer(modulus),
                                                            Integer(size)))]


def rust_grid_points(weights: Sequence[int], limits: Sequence[float]) -> list[tuple[int, ...]]:
    exact = [Fraction(limit) for limit in limits]
    return _integer_rows(_diophantine('thue_grid', _row(weights),
                                      Tuple(*[Rational(v.numerator, v.denominator) for v in exact])))


def rust_reduced_points(order: _Order, points: Sequence[tuple[int, ...]], known: Sequence[OrderElement]
                        ) -> list[tuple[int, ...]]:
    return _integer_rows(_diophantine('thue_reduced', _row(order.g), _matrix(points), _matrix(known)))


def rust_coprime_cases(primes: Sequence[int], u: int, v_bases: Sequence[int], in_v: Sequence[int]
                       ) -> list[dict[int, int]]:
    found = _diophantine('coprime_cases', _row(primes), Integer(u), _row(v_bases), _row(in_v))
    return [{k: v for k, v in _integer_rows(case)} for case in found.args]


def rust_cancelling_pair_solutions(c: int, a: int, d: int, b: int) -> set[tuple[int, int, int, int]]:
    found = port.cancelling_pair_solutions(c, a, d, b)
    assert isinstance(found, set)
    return found


# ---------------------------------------------------------------------------
# the regression tests of the Python on the port

def _checks(names: Iterable[str]) -> list[str]:
    return [name for name in names if name.startswith('test_')]


#: the digits of the conjugates of an order are not seen through the bridge; the solutions of its equation
#: are compared in test_thue_equations_agree
INTERNAL: Final[set[str]] = {'test_conjugates_of_large_units_keep_their_digits'}


@pytest.mark.parametrize('name', [name for name in _checks(vars(known_thue)) if name not in INTERNAL])
def test_known_thue_equations(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for place, function in (('thue', rust_thue), ('ThueEquation', RustThueEquation),
                            ('units_of_order', rust_units_of_order), ('elements_of_norm', rust_elements_of_norm),
                            ('_ideals_of_index', rust_ideals_of_index), ('_lattice', rust_lattice),
                            ('_grid_points', rust_grid_points), ('_reduced_points', rust_reduced_points)):
        monkeypatch.setattr(known_thue, place, function)
    vars(known_thue)[name]()


@pytest.mark.parametrize('name', _checks(vars(known_powers)))
def test_known_powers(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(known_powers, 'diophantine', rust_diophantine)
    monkeypatch.setattr(known_powers, 'cancelling_pair_solutions', rust_cancelling_pair_solutions)
    monkeypatch.setattr(known_powers, '_coprime_cases', rust_coprime_cases)
    vars(known_powers)[name]()


# ---------------------------------------------------------------------------
# the answers of the port against those of the Python

def _outcome(f: Callable[[], object]) -> object:
    """The result, or the name of the exception and its message."""
    try:
        return f()
    except (ValueError, TypeError, NotImplementedError, ArithmeticError) as error:
        assert 'not ported' not in str(error), error
        return f'{type(error).__name__}: {error}'


def _text(f: Callable[[], Solutions]) -> object:
    """The solutions as sorted texts."""
    found = _outcome(f)
    return sorted(map(str, found)) if isinstance(found, set) else found


Equation = tuple[Expr, tuple[Symbol, ...]]
EQUATIONS: Final[list[Equation]] = [
    # two cancelling pairs: over the naturals, over the integers, mixed, shifted, with coefficients
    (2**xn + 3**yn - 2**zn - 3**wn, (xn, yn, zn, wn)), (2**x + 3**y - 2**z - 3**w, (x, y, z, w)),
    (2**x + 3**yn - 2**z - 3**wn, (x, yn, z, wn)), (2**x + 3**y - 2**zn - 3**w, (x, y, zn, w)),
    (2**(xn + 1) + 3**yn - 2**zn - 3**wn, (xn, yn, zn, wn)), (4**xn + 3**yn - 4**zn - 3**wn, (xn, yn, zn, wn)),
    (2**xn + 5*3**yn - 2**zn - 5*3**wn, (xn, yn, zn, wn)), (2**x - 3*2**z + 5**y - 5**w, (x, y, z, w)),
    (Rational(1, 2)**x + 3**y - Rational(1, 2)**z - 3**w, (x, y, z, w)),
    (2**xn + 6**yn - 2**zn - 6**wn, (xn, yn, zn, wn)),
    # Størmer's equation
    (2**xn*3**yn*5**wn + 1 - z**2, (xn, yn, wn, z)), (2**xn*3**yn + 4 - z**2, (xn, yn, z)),
    # norm forms
    (x**2 + y**2 - 5**n, (x, y, n)), (x**2 + y**2 - 10**n, (x, y, n)), (x**2 + y**2 - 20*5**n, (x, y, n)),
    (x**2 + y**2 - 5**n_positive, (x, y, n_positive)), (x**2 + y**2 - 45**n, (x, y, n)),
    (x**2 + y**2 - 125*5**n, (x, y, n)), (5*x**2 + 5*y**2 - 5**n, (x, y, n)),
    (x**2 + 2*y**2 - 3**n, (x, y, n)), (x**2 + x*y + y**2 - 7**n, (x, y, n)), (x**2 - x*y + y**2 - 7**n, (x, y, n)),
    (x**2 + x*y + 2*y**2 - 2**n, (x, y, n)), (3*x**2 + 3*y**2 - 15*5**n, (x, y, n)),
    (x**2 + x*y + 41*y**2 - 43**n, (x, y, n)), (x**2 + y**2 - 5**(-n), (x, y, n)),
    (x**2 + y**2 - 65**n, (x, y, n)), (x**2 + y**2 - 25**n, (x, y, n)), (x**2 + 3*y**2 - 7**n, (x, y, n)),
    (x**2 + y**2 - 3*5**n, (x, y, n)), (xn**2 + y**2 - 5**n, (xn, y, n)),
]


@pytest.mark.parametrize('index', range(len(EQUATIONS)))
def test_exponential_equations_agree(index: int) -> None:
    eq, unknowns = EQUATIONS[index]
    assert _text(lambda: rust_diophantine(eq, syms=unknowns)) == _text(lambda: diophantine(eq, syms=unknowns))


PAIRS: Final[list[tuple[int, int, int, int]]] = [
    (1, 2, 1, 3), (1, 2, 1, 5), (1, 2, 1, 7), (1, 4, 1, 3), (1, 2, 2, 3), (1, 2, 5, 3), (3, 2, 1, 5), (1, 3, 2, 5),
    (7, 2, 3, 3), (1, 9, 1, 2), (1, 12, 1, 5), (6, 2, 4, 3), (1, 2, 1, 1000003), (5, 6, 7, 35), (1, 2, 1, 6),
    (1, 1, 1, 3), (0, 2, 1, 3)]


@pytest.mark.parametrize('index', range(len(PAIRS)))
def test_cancelling_pairs_agree(index: int) -> None:
    c, a, d, b = PAIRS[index]
    assert _outcome(lambda: rust_cancelling_pair_solutions(c, a, d, b)) == \
        _outcome(lambda: exponential_diophantine.cancelling_pair_solutions(c, a, d, b))


@pytest.mark.parametrize('seed', range(6))
def test_bounded_cancelling_pairs_agree(seed: int) -> None:
    """``power_sum_solutions`` of two cancelling pairs in ranges of every kind (families along half-lines and
    lines, in one and two parameters, and finite lists)."""
    rng = random.Random(stable_seed('cancelling pairs', seed))
    one = Fraction(1)
    for _ in range(5):
        a, b = rng.choice([(2, 3), (3, 2), (2, 5), (4, 3), (3, 5)])
        first, second = Fraction(rng.choice([1, 2, -1])), Fraction(rng.choice([1, 3, -1]), rng.choice([1, 2]))
        ratios = (Fraction(a)**rng.randint(-2, 2), Fraction(b)**rng.randint(-2, 2))
        order = rng.sample(range(4), 4)
        terms: list[tuple[Fraction, tuple[Fraction, ...]]] = []
        for place, base, c in zip(order, (a, a, b, b), (first, -first*ratios[0], second, -second*ratios[1])):
            value = Fraction(base)**rng.choice([1, 1, 1, -1])
            terms.append((c, tuple(value if k == place else one for k in range(4))))
        choices: list[Bounds] = [(None, None), (0, None), (None, 3), (-2, 5), (1, None)]
        bounds = [rng.choice(choices) for _ in range(4)]

        def answer(function: Callable[..., tuple[set[tuple[int, ...]], object]]) -> object:
            def run() -> object:
                points, families = function(terms, bounds)
                return sorted(points), families
            return _outcome(run)
        assert answer(port.power_sum_solutions) == answer(exponential_diophantine.power_sum_solutions), (terms, bounds)


#: orders Z[alpha]: pure cubic (maximal and not), totally real, quartic, quintic
ORDERS: Final[list[list[int]]] = [[1, 0, 0, -2], [1, 0, 0, -16], [1, 1, -8, -16], [1, 0, -3, -1], [1, -5, -2, -2, 4],
                                  [1, 0, -4, 0, 1], [1, -1, 0, 0, 0, 1]]


@pytest.mark.parametrize('index', range(len(ORDERS)))
def test_ideals_agree(index: int) -> None:
    g = ORDERS[index]
    with at_precision(30):
        order = _Order(g)
    # (a prime beyond 2**32: the products modulo it do not fit a machine word)
    for N in [*range(1, 41), 64, 216, 1000, 6000, 4294967311, 31*43*109]:
        assert _outcome(lambda: rust_ideals_of_index(order, N)) == \
            _outcome(lambda: thue_equation._ideals_of_index(order, N)), (g, N)


@pytest.mark.parametrize('index', range(len(ORDERS)))
def test_elements_of_norms_agree(index: int) -> None:
    """The classes of associates by their ideals: the representatives depend on the fundamental units, which may
    differ by units of equal heights."""
    g = ORDERS[index]
    size = len(g) - 1
    units, _ = units_of_order(g)
    with at_precision(30):
        order = _Order(g)
    basis = [tuple(1 if i == j else 0 for j in range(size)) for i in range(size)]

    def classes(found: Sequence[OrderElement], norm: int) -> Ideals:
        # (for the norms 1 and -1 the one class of the units, by its representative 1)
        assert all(order.norm(beta) == (1 if abs(norm) == 1 else norm) for beta in found)
        return sorted(thue_equation._lattice([order.multiply(beta, e) for e in basis], abs(norm), size)
                      for beta in found)
    for norm in (1, -1, 2, -2, 3, 4, -4, 5, 8, -9, 16, 20):
        assert _outcome(lambda: classes(rust_elements_of_norm(g, norm, units), norm)) == \
            _outcome(lambda: classes(thue_equation.elements_of_norm(g, norm, units), norm)), (g, norm)


def test_grids_agree() -> None:
    rng = random.Random(stable_seed('grids'))
    for weights in ([1, 1, 1], [1, 2], [1, 1, 2], [1, 2, 2], [2, 2], [1, 1, 1, 1], [2]):
        for _ in range(4):
            limits = [rng.randint(1, 60)/16 for _ in weights]
            assert rust_grid_points(weights, limits) == thue_equation._grid_points(weights, limits), (weights, limits)


Coefficients = tuple[list[int], list[int]]
#: forms and right-hand sides
THUE: Final[list[Coefficients]] = [
    ([1, 0, 0, 0, 0, 0, -2], [1, -1]), ([1, -1, 0, 0, 0, 1], [1, -1, 4, 13]), ([1, 0, 0, -2], [6000, 10**5, 1000, -17]),
    ([1, -1, -6, 1, 1], [1, 4, -4]), ([1, -5, -2, -2, 4], [-4, 4, 1, -2]), ([-4, -1, 1, 0, 3], [3]),
    ([2, 3, 0, 5], [1, 10, -6]), ([1, 0, 0, 0, 1], [2, 17]), ([1, 0, -3, -1], [3, 19, 57])]


@pytest.mark.parametrize('index', range(len(THUE)))
def test_thue_equations_agree(index: int) -> None:
    u, v = Symbol('u'), Symbol('v')
    coefficients, values = THUE[index]
    top = len(coefficients) - 1
    form: Union[Expr, int] = 0
    for i, c in enumerate(coefficients):
        form = form + Integer(c)*u**(top - i)*v**i
    assert isinstance(form, Expr)
    expression: Expr = form
    for m in values:
        assert _outcome(lambda: rust_thue(expression, m, u, v)) == _outcome(lambda: thue(expression, m, u, v)), \
            (coefficients, m)
