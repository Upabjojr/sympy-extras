"""The noon round, tasks ME (eigenvalues of matrices with parameters) and MS
(singular value decompositions) in the Rust port: the Python regression tests,
which check the answers exactly and at 40 to 60 digits, run with the functions
of the port in the place of the Python ones, and the answers of the two
compared on the same matrices."""
from __future__ import annotations

from types import ModuleType
from typing import Callable, Final, Optional, Sequence, Union

import pytest

from sympy_extras.core import E, EulerGamma, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.functions import cos, cosh, exp, log, sin, sinh, tan, tanh
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices import eigen as python_eigen
from sympy_extras.matrices import svd_numberfield as python_field
from sympy_extras.matrices.eigen import Eigenspace, JordanChains
from sympy_extras.matrices.svd_numberfield import Embedding, RealField
from sympy_extras.matrices.tests import test_noon_ME as eigen_tests
from sympy_extras.matrices.tests import test_noon_MS as svd_tests
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.complexrootof import rootof
from sympy_extras.settings import configure

from .conftest import load

# the modules, not the functions of the same names in the package
import sympy_extras.matrices.svd  # noqa: F401
import sys

python_svd: Final[ModuleType] = sys.modules['sympy_extras.matrices.svd']

rc = load("sympy_extras_rs.core")
NONE = Symbol('NONE')
x, t, a, b = Symbol('x'), Symbol('t'), Symbol('a'), Symbol('b')
p, u = Symbol('p', positive=True), Symbol('u', real=True)
two, three = Integer(2), Integer(3)
c2, c3 = two**Rational(1, 3), three**Rational(1, 3)

Entries = Sequence[Sequence[Union[int, Expr]]]
Triple = tuple[ExprMatrix, ExprMatrix, ExprMatrix]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

#: the calls are made inside `configure(assume_schanuel=False)` of the port
_schanuel: dict[str, bool] = {'assumed': True}


def _call(name: str, *args: Basic) -> Basic:
    wanted: list[object] = ['eigen', [Symbol(name), *args]]
    if not _schanuel['assumed']:
        wanted = ['without_schanuel', [Symbol('eigen'), Symbol(name), *args]]
    found = rc.logic_call(*wanted)
    assert isinstance(found, Basic)
    return found


def _encoded(m: ExprMatrix) -> Basic:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _matrix(e: Basic) -> ExprMatrix:
    rows, cols, entries = e.args
    return ExprMatrix(int(str(rows)), int(str(cols)), [as_expr(c) for c in entries.args])


def _triple(e: Basic) -> Triple:
    left, middle, right = (_matrix(part) for part in e.args)
    return left, middle, right


def rust_eigenvalues(m: ExprMatrix) -> dict[Expr, int]:
    return {as_expr(pair.args[0]): int(str(pair.args[1])) for pair in _call('eigenvalues', _encoded(m)).args}


def rust_eigenvectors(m: ExprMatrix) -> list[tuple[Expr, int, list[ExprMatrix]]]:
    return [(as_expr(part.args[0]), int(str(part.args[1])), [_matrix(v) for v in part.args[2].args])
            for part in _call('eigenvectors', _encoded(m)).args]


def rust_jordan_form(m: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix]:
    left, right = (_matrix(part) for part in _call('jordan_form', _encoded(m)).args)
    return left, right


def rust_is_diagonalizable(m: ExprMatrix) -> bool:
    return str(_call('is_diagonalizable', _encoded(m))) == 'True'


def rust_eigenspaces(m: ExprMatrix, symbol: Symbol) -> Basic:
    return _call('eigenspaces', _encoded(m), symbol)


def rust_jordan_chains(m: ExprMatrix, symbol: Symbol) -> Basic:
    return _call('jordan_chains', _encoded(m), symbol)


def rust_svd(m: ExprMatrix) -> Triple:
    return _triple(_call('svd', _encoded(m)))


def rust_singular_values(m: ExprMatrix) -> list[Expr]:
    return [as_expr(value) for value in _call('singular_values', _encoded(m)).args]


def rust_number_field_matrix(m: ExprMatrix) -> Optional[tuple[ExprMatrix, RealField]]:
    found = _call('number_field_matrix', _encoded(m))
    if found == NONE:
        return None
    written, generator, coefficients, value, _ = found.args
    assert isinstance(generator, Symbol)
    polynomial = [c.as_fraction() for c in coefficients.args if isinstance(c, Rational)]
    # (the interval is not given by the bridge: the field is not used for a computation here)
    embedding = Embedding(polynomial[0], polynomial[0], as_expr(value))
    return _matrix(written), RealField(generator, polynomial, [embedding])


def rust_real_field_svd(m: ExprMatrix, field: RealField, size: Optional[int] = None) -> list[Triple]:
    top = len(field.polynomial) - 1
    polynomial: Expr = Integer(0)
    for k, c in enumerate(field.polynomial):
        polynomial = polynomial + Rational(c.numerator, c.denominator)*field.generator**(top - k)
    sizes = [] if size is None else [Integer(size)]
    return [_triple(part) for part in _call('real_field_svd', _encoded(m), polynomial, field.generator, *sizes).args]


# ---------------------------------------------------------------------------
# the Python regression tests with the functions of the port

EIGEN_TESTS: list[Callable[[], None]] = [
    eigen_tests.test_roots_of_rationals_in_the_entries,
    eigen_tests.test_radicals_of_a_parameter,
    eigen_tests.test_functions_of_the_multiples_of_one_argument,
]

SVD_TESTS: list[Callable[[], None]] = [
    svd_tests.test_several_radicals,
    svd_tests.test_cube_roots_and_nested_radicals,
    svd_tests.test_radicals_with_i,
    svd_tests.test_complex_radicals,
    svd_tests.test_rank_deficient_and_rectangular_with_radicals,
    svd_tests.test_a_root_which_is_not_real_is_refused,
    svd_tests.test_numbers_which_are_not_algebraic,
    svd_tests.test_denominators_with_symbols,
    svd_tests.test_exponential_of_i_x,
    svd_tests.test_expressions_not_known_to_be_real_are_refused,
    svd_tests.test_number_field_matrix,
    svd_tests.test_real_field_svd_with_i,
]


@pytest.mark.parametrize('test', EIGEN_TESTS, ids=lambda f: f.__name__)
def test_eigen_regressions(monkeypatch: pytest.MonkeyPatch, test: Callable[[], None]) -> None:
    # (the tests import the functions from the module when they run)
    monkeypatch.setattr(python_eigen, 'eigenvalues', rust_eigenvalues)
    monkeypatch.setattr(python_eigen, 'eigenvectors', rust_eigenvectors)
    monkeypatch.setattr(python_eigen, 'jordan_form', rust_jordan_form)
    monkeypatch.setattr(python_eigen, 'is_diagonalizable', rust_is_diagonalizable)
    test()


@pytest.mark.parametrize('test', SVD_TESTS, ids=lambda f: f.__name__)
def test_svd_regressions(monkeypatch: pytest.MonkeyPatch, test: Callable[[], None]) -> None:
    monkeypatch.setattr(svd_tests, 'svd', rust_svd)
    monkeypatch.setattr(svd_tests, 'singular_values', rust_singular_values)
    monkeypatch.setattr(svd_tests, 'number_field_matrix', rust_number_field_matrix)
    monkeypatch.setattr(svd_tests, 'real_field_svd', rust_real_field_svd)
    test()


# ---------------------------------------------------------------------------
# the answers of the two on the same matrices

def outcome(f: Callable[[], object]) -> str:
    """The answer, or the class and the message of the error."""
    try:
        return str(f())
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return 'NotImplementedError: %s' % (error,)
    except (ValueError, ArithmeticError) as error:
        return type(error).__name__


def _spaces(found: list[Eigenspace]) -> Basic:
    return Tuple(*[Tuple(s.factor, s.symbol, Integer(s.multiplicity), Tuple(*[_encoded(v) for v in s.basis]))
                   for s in found])


def _groups(found: list[JordanChains]) -> Basic:
    return Tuple(*[Tuple(g.factor, g.symbol, Integer(g.multiplicity),
                         Tuple(*[Tuple(*[_encoded(v) for v in chain]) for chain in g.chains])) for g in found])


_BLOCK: Final[Entries] = [[cos(t), -sin(t), 0, 0], [sin(t), cos(t), 0, 0], [0, 0, cos(t), -sin(t)],
                          [0, 0, sin(t), cos(t)]]
_COUPLED: Final[Entries] = [[cos(t), -sin(t), 1, 0], [sin(t), cos(t), 0, 1], [0, 0, cos(t), -sin(t)],
                            [0, 0, sin(t), cos(t)]]

EIGEN: Final[list[Entries]] = [
    # constants
    [[pi, 1], [1, 0]], [[E, 1], [0, pi]], [[pi, 1], [0, pi]], [[pi, 1], [1, E]], [[pi*t, E], [1, t]],
    [[pi, 1, 0], [0, pi, 1], [0, 0, E]], [[EulerGamma, 1], [1, 0]],
    # roots of rational numbers
    [[0, c2], [1, 0]], [[c2, 1], [0, c2]], [[c2, 1], [1, 0]], [[c2, 0], [0, c2**2]], [[c2, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[Integer(5)**Rational(1, 4), 1], [1, 0]], [[c2 + I, 1], [1, c2 - I]], [[c3, 1], [c2, 0]], [[t, c2], [1, t]],
    # ([[3**(1/3), sqrt(2)], [1, 2**(1/3)]], a field of degree 18, takes the Python half a minute, near the time limit)
    # radicals of a parameter
    [[sqrt(t), 1], [1, 0]], [[sqrt(t + 2), 3], [1, 0]], [[sqrt(t), t], [1, sqrt(t)]],
    [[t**Rational(1, 3), 1], [0, sqrt(t)]], [[sqrt(t), 1, 0], [0, sqrt(t), 0], [0, 0, t]], [[sqrt(t**2 + 1), 1], [1, 0]],
    # functions of the multiples of one argument
    [[cos(t), -sin(t)], [sin(t), cos(t)]], [[cos(t), sin(t)], [sin(t), -cos(t)]], [[cosh(t), sinh(t)], [sinh(t), cosh(t)]],
    [[exp(t), 1], [0, exp(2*t)]], [[sin(t), 1], [1, sin(2*t)]], [[sin(t), 1], [1, log(t)]],
    [[exp(t), sin(t)], [cos(t), exp(-t)]], [[tan(t), 1], [1, sin(2*t)]],
    [[cos(t), -sin(t), 0], [sin(t), cos(t), 0], [0, 0, 1]], [[cos(2*t), sin(t)], [-sin(t), cos(2*t)]],
    [[cos(t), 1, 0], [0, cos(t), sin(t)], [0, 0, cos(t)]], [[sinh(t), cosh(t)], [1, tanh(t)]],
    [[cos(t/2), sin(t)], [-sin(t), cos(t/2)]], [[cos(t) + sin(t), 1], [1, cos(t) - sin(t)]], _BLOCK, _COUPLED,
    [[sin(t)**2, 0], [0, 1 - cos(t)**2]],
    # arguments which are not independent modulo the constants, several logarithms: refused
    [[sin(t), 1], [1, sin(t + 1)]], [[log(t), 1], [1, log(t + 1)]], [[sin(13*t), sin(t)], [1, 0]],
]

EIGEN_FUNCTIONS: Final[list[tuple[str, Callable[[ExprMatrix], object], Callable[[ExprMatrix], object]]]] = [
    ('eigenspaces', lambda m: _spaces(python_eigen.eigenspaces(m, x)), lambda m: rust_eigenspaces(m, x)),
    ('jordan_chains', lambda m: _groups(python_eigen.jordan_chains(m, x)), lambda m: rust_jordan_chains(m, x)),
    ('eigenvalues', python_eigen.eigenvalues, rust_eigenvalues),
    ('eigenvectors', python_eigen.eigenvectors, rust_eigenvectors),
    ('jordan_form', python_eigen.jordan_form, rust_jordan_form),
    ('is_diagonalizable', python_eigen.is_diagonalizable, rust_is_diagonalizable),
]


@pytest.mark.parametrize('name, python, rust', EIGEN_FUNCTIONS, ids=[name for name, _, _ in EIGEN_FUNCTIONS])
@pytest.mark.parametrize('rows', EIGEN, ids=str)
def test_eigen_agrees(name: str, python: Callable[[ExprMatrix], object], rust: Callable[[ExprMatrix], object],
                      rows: Entries) -> None:
    m = ExprMatrix.from_rows(rows)
    assert outcome(lambda: rust(m)) == outcome(lambda: python(m)), name


def test_constants_without_schanuel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_schanuel, 'assumed', False)
    one: Entries = [[pi, 1], [0, 1]]
    both: Entries = [[pi, 1], [1, E]]
    with configure(assume_schanuel=False):
        for rows in (one, both):
            m = ExprMatrix.from_rows(rows)
            assert outcome(lambda: rust_eigenvalues(m)) == outcome(lambda: python_eigen.eigenvalues(m))
    with pytest.raises(NotImplementedError):
        rust_eigenvalues(ExprMatrix.from_rows(both))


REPEATED: Final[list[Entries]] = [
    [[0, 2, b, 0], [1, 0, 0, b], [0, 0, 0, 2], [0, 0, 1, 0]], [[sqrt(two), a], [0, sqrt(two)]],
    [[0, 3, 1, b], [1, 0, b, 0], [0, 0, 0, 3], [0, 0, 1, 0]], [[pi, a], [0, pi]], [[I, a], [0, I]],
    [[a, b], [0, a]], [[a, 1], [0, b]], [[1, 2, 3], [0, 1, a]], [[sin(t), a], [0, sin(t)]], [[c2, a], [0, c2]],
]


@pytest.mark.parametrize('rows', REPEATED, ids=str)
def test_repeated_eigenvalue_parts(rows: Entries) -> None:
    m = ExprMatrix.from_rows(rows)
    expected = python_eigen._repeated_eigenvalue_parts(m)
    assert str(list(_call('repeated_eigenvalue_parts', _encoded(m)).args)) == str(expected)


_ROOT: Final[Expr] = rootof(x**3 - x - 1, 0)
_INDEXED: Final[Expr] = indexed_root(x**3 - 3*x + 1, x, 1)

NUMBERS: Final[list[Entries]] = [
    [[sqrt(two), sqrt(three)], [1, sqrt(two)]], [[sqrt(two), sqrt(Integer(6))], [sqrt(three), 1]],
    [[two**Rational(1, 4), sqrt(two)], [1, 0]], [[_ROOT, sqrt(two)], [1, 1]], [[_INDEXED, sqrt(three)], [2, 0]],
    [[c2, 1], [0, 1]], [[sqrt(1 + sqrt(two)), 1], [0, 1]], [[sqrt(two), I], [1, 1]], [[I*sqrt(two), 1], [0, 1]],
    [[sqrt(two), sqrt(three)*I]], [[1/sqrt(two), I/sqrt(two)], [I/sqrt(two), 1/sqrt(two)]],
    [[(-two)**Rational(1, 3), 1], [0, 1]], [[sqrt(1 + I), 1], [1, 2]], [[1, I*sqrt(two)], [sqrt(three), I*sqrt(Integer(6))]],
    [[rootof(x**3 - x - 1, 1), 1], [1, 2]],
    # a degree above 16
    [[sqrt(two), sqrt(three), sqrt(Integer(5)), sqrt(Integer(7)), sqrt(Integer(11))]],
]

MIXED: Final[list[Entries]] = [
    # numbers which are not algebraic
    [[pi, 1], [0, 1]], [[pi, E], [1, 2]], [[pi, 2*pi], [1, 2]], [[pi, I], [0, sqrt(two)]], [[log(two), 1, 0], [0, 1, pi]],
    [[pi, 1], [1, 1/pi]], [[pi*I, 1], [1, 0]], [[3, 0], [0, pi]], [[exp(I), 1], [0, 1]], [[1/(1 - pi), 1], [0, 2]],
    # denominators with symbols, exponentials, expressions which are not known to be real
    [[1/a, 1, 0], [0, 1, a], [1, 0, 1]], [[1/a, 0], [0, 2]], [[1/a, I], [0, 1]], [[a/(a - 1), 1], [0, 1/(a + 1)]],
    [[1/a, 1/b]], [[1/p, 0], [0, 1/p]], [[-1/p, 0], [0, 1]], [[exp(I*u), u], [0, 1]], [[1/sqrt(t), 1], [0, 1]],
    [[1/sqrt(t), 2/sqrt(t)]], [[sqrt(t), 1], [1, 0]], [[1/sqrt(p), 1], [0, 1]], [[sqrt(t), 1]], [[log(t), 1], [0, 1]],
    [[sqrt(p), 1]], [[1/(a + I), 1], [0, 1]],
]


@pytest.mark.parametrize('rows', NUMBERS + MIXED, ids=str)
def test_svd_agrees(rows: Entries) -> None:
    m = ExprMatrix.from_rows(rows)
    assert outcome(lambda: rust_svd(m)) == outcome(lambda: python_svd.svd(m))
    assert outcome(lambda: rust_singular_values(m)) == outcome(lambda: python_svd.singular_values(m))


@pytest.mark.parametrize('rows', NUMBERS + [[[1, I]], [[pi, 1]], [[a, 1]]], ids=str)
def test_number_field_matrix_agrees(rows: Entries) -> None:
    m = ExprMatrix.from_rows(rows)

    def python() -> Basic:
        found = python_field.number_field_matrix(m)
        if found is None:
            return NONE
        written, field = found
        embedding = field.embeddings[0]
        return Tuple(_encoded(written), field.generator,
                     Tuple(*[Rational(c.numerator, c.denominator) for c in field.polynomial]), embedding.value,
                     Tuple(*(embedding.basis.expressions if embedding.basis is not None else [])))

    assert outcome(lambda: _call('number_field_matrix', _encoded(m))) == outcome(python)


@pytest.mark.parametrize('rows, size', [
    ([[a, I]], None), ([[a, 1], [1, a]], None), ([[a, 2], [1, a]], 2), ([[a, 2*I], [-I, a]], 2), ([[a, I], [1, 0], [0, a*I]], None),
    ([[sqrt(a), 1]], None), ([[a, 2], [1, a]], 3)], ids=str)
def test_real_field_svd_agrees(rows: Entries, size: Optional[int]) -> None:
    m = ExprMatrix.from_rows(rows)
    field = python_field.real_embeddings(a**2 - 2, a)
    assert outcome(lambda: rust_real_field_svd(m, field, size)) == outcome(lambda: python_field.real_field_svd(m, field, size))
