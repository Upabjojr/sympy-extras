"""Batch 40, task B40M, in the Rust port against the Python: the singular value
decomposition of numbers with a complex denominator and its ordered singular
values, the elementary divisors of matrices of functions of one argument, of
``pi`` and ``E`` and of radicals, the spectral operations over the number field
of one real algebraic number, the cases of the parameters at such numbers and
for entries with ``I``, and the full partial fraction decomposition with
radicals of a parameter and several transcendental numbers. The regression
tests of the Python (``test_batch40_B40M.py`` of ``matrices`` and of ``polys``),
which check the answers at 50 digits, run with the functions of the port in the
place of the Python ones, and the answers of the two are compared."""
from __future__ import annotations

from typing import Callable, Final, Union

import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, Tuple, pi, sqrt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.logic import Boolean, false, true
from sympy_extras.functions import cos, cosh, exp, log, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.eigen import eigenvectors, is_diagonalizable, jordan_form
from sympy_extras.matrices.normalforms import elementary_divisors
from sympy_extras.matrices.parametric import parametric_cases
from sympy_extras.matrices.svd import svd
from sympy_extras.matrices.tests import test_batch40_B40M as matrix_tests
from sympy_extras.polys.complexrootof import rootof
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.tests import test_batch40_B40M as fraction_tests

from .conftest import load

rc = load('sympy_extras_rs.core')
R = ExprMatrix.from_rows
a, b, t, x = Symbol('a'), Symbol('b'), Symbol('t'), Symbol('x')
two, three = Integer(2), Integer(3)
#: the real root of a**3 - a - 1, and a root of a**3 - 3*a + 1
r: Final[Expr] = rootof(a**3 - a - 1, 0)
c: Final[Expr] = 2*cos(2*pi/9)

Triple = tuple[ExprMatrix, ExprMatrix, ExprMatrix]
Eigenvectors = list[tuple[Expr, int, list[ExprMatrix]]]
Cases = list[tuple[Boolean, Union[bool, int]]]


# ---------------------------------------------------------------------------
# the functions of the port with the signatures of the Python ones

def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('with_floats', [Symbol('eigen'), Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _encoded(m: ExprMatrix) -> Basic:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _matrix(e: Basic) -> ExprMatrix:
    rows, cols, entries = e.args
    return ExprMatrix(int(str(rows)), int(str(cols)), [as_expr(v) for v in entries.args])


def rust_svd(m: ExprMatrix, ordered: bool = False) -> Triple:
    left, middle, right = (_matrix(part) for part in _call('svd', _encoded(m), *([true] if ordered else [])).args)
    return left, middle, right


def rust_elementary_divisors(m: ExprMatrix, v: Symbol) -> list[tuple[Expr, int]]:
    return [(as_expr(part.args[0]), int(str(part.args[1]))) for part in _call('elementary_divisors', _encoded(m), v).args]


def rust_eigenvectors(m: ExprMatrix) -> Eigenvectors:
    return [(as_expr(part.args[0]), int(str(part.args[1])), [_matrix(v) for v in part.args[2].args])
            for part in _call('eigenvectors', _encoded(m)).args]


def rust_jordan_form(m: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix]:
    left, right = (_matrix(part) for part in _call('jordan_form', _encoded(m)).args)
    return left, right


def rust_is_diagonalizable(m: ExprMatrix) -> bool:
    return str(_call('is_diagonalizable', _encoded(m))) == 'True'


def rust_parametric_cases(m: ExprMatrix, operation: str) -> Cases:
    """The cases of the operations ``rank`` and ``is_diagonalizable``."""
    cases: Cases = []
    for case in _call('parametric_cases', Symbol(operation), _encoded(m)).args:
        condition, answer = case.args
        assert isinstance(condition, Boolean)
        cases.append((condition, int(str(answer)) if operation == 'rank' else str(answer) == 'True'))
    return cases


def rust_apart(f: Expr, v: Symbol, full: bool = False, cases: bool = False) -> Expr:
    if cases:
        found = rc.polytools_call('apart_cases', [f, true if full else false], [v])
    else:
        found = rc.polytools_call('apart_full' if full else 'apart', [f], [v])
    return as_expr(found)


# ---------------------------------------------------------------------------
# the Python regression tests with the functions of the port

MATRIX_TESTS: list[Callable[[], None]] = [
    matrix_tests.test_svd_of_numbers_with_a_complex_denominator,
    matrix_tests.test_svd_ordered_singular_values,
    matrix_tests.test_svd_ordered_refusals,
    matrix_tests.test_elementary_divisors_of_functions_and_numbers,
    matrix_tests.test_elementary_divisors_over_an_extension_are_refused,
    matrix_tests.test_spectral_operations_over_one_real_algebraic_number,
    matrix_tests.test_parametric_cases_at_real_algebraic_numbers,
    matrix_tests.test_parametric_cases_with_i,
]

FRACTION_TESTS: list[Callable[[], None]] = [
    fraction_tests.test_full_decomposition_with_radicals_of_a_parameter,
    fraction_tests.test_cases_where_a_radical_of_the_parameter_is_a_root,
    fraction_tests.test_full_decomposition_with_pi_and_e,
    fraction_tests.test_radicals_beside_other_parameters_are_refused,
]


@pytest.mark.parametrize('known', MATRIX_TESTS, ids=lambda f: f.__name__)
def test_known_matrices(known: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(matrix_tests, 'svd', rust_svd)
    monkeypatch.setattr(matrix_tests, 'elementary_divisors', rust_elementary_divisors)
    monkeypatch.setattr(matrix_tests, 'eigenvectors', rust_eigenvectors)
    monkeypatch.setattr(matrix_tests, 'jordan_form', rust_jordan_form)
    monkeypatch.setattr(matrix_tests, 'is_diagonalizable', rust_is_diagonalizable)
    monkeypatch.setattr(matrix_tests, 'parametric_cases', rust_parametric_cases)
    known()


@pytest.mark.parametrize('known', FRACTION_TESTS, ids=lambda f: f.__name__)
def test_known_fractions(known: Callable[[], None], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fraction_tests, 'apart', rust_apart)
    known()


# ---------------------------------------------------------------------------
# the answers of the two compared

def _outcome(f: Callable[[], object]) -> str:
    """The text of the answer, or the name and the message of the error."""
    try:
        return repr(f())
    except (NotImplementedError, ValueError) as error:
        assert 'not ported' not in str(error), error
        return '%s: %s' % (type(error).__name__, error)


NUMBERS: Final[list[ExprMatrix]] = [
    R([[1/(1 + I*pi), 1], [0, 1]]), R([[1/(1 + I*pi)]]), R([[1/(log(two) + I), pi], [1, 0]]),
    R([[1/(cos(Integer(1)) - I*pi), 1], [0, 1]])]


@pytest.mark.parametrize('m', NUMBERS, ids=str)
def test_svd_of_numbers_agrees(m: ExprMatrix) -> None:
    assert _outcome(lambda: rust_svd(m)) == _outcome(lambda: svd(m))


ORDERED: Final[list[ExprMatrix]] = [
    R([[a, 0], [0, 2]]), R([[a, 1], [1, a]]), R([[a, 0, 0], [0, 1, 0], [0, 0, 2]]), R([[a, I], [0, 1]]),
    R([[1/(a + 3), 0], [0, 1]]), R([[a**2 - 2, 0], [0, 1]]), R([[a**3 - a - 1, 0], [0, 1]]), R([[a, 2*a]]),
    R([[2, 0], [0, 3]]), R([[a, 0], [0, b]]), R([[exp(a), 0], [0, 2]]),
    R([[a*(a - 1)*(a - 2)*(a - 3)*(a - 4), 0], [0, 1]])]


@pytest.mark.parametrize('m', ORDERED, ids=str)
def test_ordered_svd_agrees(m: ExprMatrix) -> None:
    assert _outcome(lambda: rust_svd(m, True)) == _outcome(lambda: svd(m, ordered=True))


DIVISORS: Final[list[ExprMatrix]] = [
    R([[cos(t), -sin(t)], [sin(t), cos(t)]]), R([[exp(t), 1], [0, exp(-t)]]), R([[pi, 1, 0], [0, pi, 0], [0, 0, E]]),
    R([[0, a], [1, 0]]), R([[0, sqrt(a)], [1, 0]]), R([[sin(t), 1], [0, sin(2*t)]]), R([[cos(t), 1], [0, cos(2*t)]]),
    R([[cosh(t), 1], [0, cosh(2*t)]]), R([[sin(t)**2, 0], [0, 1 - cos(t)**2]]), R([[I*a, 1], [0, sqrt(two)]]),
    R([[two**Rational(1, 3), 1], [0, two**Rational(1, 3)]])]


@pytest.mark.parametrize('m', DIVISORS, ids=str)
def test_elementary_divisors_agree(m: ExprMatrix) -> None:
    assert _outcome(lambda: rust_elementary_divisors(m, x)) == _outcome(lambda: elementary_divisors(m, x))


SPECTRAL: Final[list[ExprMatrix]] = [
    R([[r, 1], [0, r**3 - 1]]), R([[c, 1], [0, c**3 - 2*c + 1]]), R([[r, 1], [r**2, 2]]), R([[0, -r], [1, 0]]),
    R([[sin(pi/7), 1], [1, -sin(pi/7)]])]


@pytest.mark.parametrize('m', SPECTRAL, ids=str)
def test_spectral_operations_agree(m: ExprMatrix) -> None:
    assert rust_is_diagonalizable(m) == is_diagonalizable(m)
    assert _outcome(lambda: rust_eigenvectors(m)) == _outcome(lambda: eigenvectors(m))
    assert _outcome(lambda: rust_jordan_form(m)) == _outcome(lambda: jordan_form(m))


PARAMETRIC: Final[list[ExprMatrix]] = [
    R([[a, 1], [0, a**3 - 1]]), R([[a, 1], [0, a**3 - 2*a + 1]]), R([[I*a, 1], [0, 1]]), R([[I*a, 1], [0, I]]),
    R([[I*a, 1], [1, a]]), R([[a - I, 1], [1, a + I]]), R([[sqrt(two)*a, 1], [0, 2]]), R([[a + I*b, 1], [0, 1]])]


@pytest.mark.parametrize('m', PARAMETRIC, ids=str)
def test_parametric_cases_agree(m: ExprMatrix) -> None:
    assert _outcome(lambda: rust_parametric_cases(m, 'is_diagonalizable')) == \
        _outcome(lambda: parametric_cases(m, 'is_diagonalizable'))
    assert _outcome(lambda: rust_parametric_cases(m, 'rank')) == _outcome(lambda: parametric_cases(m, 'rank'))


def _terms(e: Expr) -> list[str]:
    """The terms as text, sorted (those of each case of a ``Piecewise``): the
    order in which two ``RootSum`` are printed is that of the numbers of
    their dummies."""
    if isinstance(e, Piecewise):
        return [text for pair in e.args for text in [*_terms(as_expr(pair.args[0])), str(pair.args[1])]]
    return sorted(str(term) for term in Add.make_args(e))


def _fraction(f: Callable[[], Expr]) -> list[str]:
    try:
        return _terms(f())
    except NotImplementedError as error:
        assert 'not ported' not in str(error), error
        return [str(error)]


FRACTIONS: Final[list[Expr]] = [
    1/((x**2 - sqrt(a))*(x - 1)), 1/(x**2 + sqrt(a)*x + 1), x/((x - sqrt(a))**2*(x + 1)),
    1/((x - a**Rational(1, 3))*(x - 2)), 1/((x - a**Rational(3, 2))*(x - 1)), 1/(x**2 + sqrt(a)),
    1/((x - sqrt(a))*(x - I)), 1/((x - sqrt(a))*(x - pi)), 1/((x - pi)*(x - E)), 1/((x**2 + E)*(x**2 + pi)),
    1/((x - pi)*(x - E)*(x - log(two))), 1/((x - pi*a)*(x - E)), 1/((x - sqrt(a))*(x - b)),
    1/((x - log(two))*(x - log(three))), 1/((x - sqrt(a))*(x - exp(a)))]


@pytest.mark.parametrize('f', FRACTIONS, ids=str)
@pytest.mark.parametrize('cases', [False, True])
def test_full_apart_agrees(f: Expr, cases: bool) -> None:
    assert _fraction(lambda: rust_apart(f, x, full=True, cases=cases)) == \
        _fraction(lambda: apart(f, x, full=True, cases=cases))
