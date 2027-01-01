"""Wave 32, the normal forms and the decompositions of the noon round in the
Rust port against the Python: the pivoted LDL decomposition, the Smith and
Hermite forms over the integers and the Gaussian integers, the normal forms and
the decompositions of matrices whose kernels are not symbols, and the cases of
the parameters of the normal forms and of the diagonalisation. The Python
regression tests (``matrices/tests/test_noon_MN.py``, ``test_decompositions.py``
and ``test_normalforms.py``, which multiply the factors back in SymPy and
evaluate them with mpmath) run with the functions of the port in the place of
the Python ones, and the answers of the two are compared."""
from __future__ import annotations

import importlib
import random
from typing import Callable, Optional, Sequence, Union

import pytest

from sympy_extras.core import Float, I, Integer, Rational, Symbol, Tuple
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import cos, exp, sin, sqrt
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices import decompositions as dc
from sympy_extras.matrices import normalforms as nf
from sympy_extras.matrices.decompositions import LUDecomposition, PivotedLDLDecomposition
from sympy_extras.matrices.normalforms import SmithDecomposition
from sympy_extras.matrices.parametric import parametric_cases

from .conftest import load

rc = load("sympy_extras_rs.core")
x, a, b, t = Symbol('x'), Symbol('a'), Symbol('b'), Symbol('t')
NONE = Symbol('NONE')
Pair = tuple[ExprMatrix, ExprMatrix]
Answer = Union[bool, Optional[Pair], SmithDecomposition]


# ---------------------------------------------------------------------------
# the functions of the port

def _matrix(m: ExprMatrix) -> Tuple:
    return Tuple(Integer(m.rows), Integer(m.cols), Tuple(*m.entries))


def _call(name: str, *args: Basic) -> Basic:
    found = rc.logic_call('with_floats', [Symbol('eigen'), Symbol(name), *args])
    assert isinstance(found, Basic)
    return found


def _expr(e: Basic) -> Expr:
    assert isinstance(e, Expr)
    return e


def _read(found: Basic) -> ExprMatrix:
    rows, cols, entries = found.args
    return ExprMatrix(int(str(rows)), int(str(cols)), [_expr(e) for e in entries.args])


def _numbers(found: Basic) -> tuple[int, ...]:
    return tuple(int(str(k)) for k in found.args)


def _pair(found: Basic) -> Pair:
    first, second = found.args
    return _read(first), _read(second)


def _variable(v: Optional[Symbol]) -> list[Basic]:
    return [] if v is None else [v]


def _pivoted_ldl(m: ExprMatrix) -> PivotedLDLDecomposition:
    lower, diagonal, permutation, blocks = _call('pivoted_ldl', _matrix(m)).args
    return PivotedLDLDecomposition(_read(lower), _read(diagonal), _numbers(permutation), _numbers(blocks))


def _lu(m: ExprMatrix) -> LUDecomposition:
    lower, upper, permutation, rank = _call('lu', _matrix(m)).args
    return LUDecomposition(_read(lower), _read(upper), _numbers(permutation), int(str(rank)))


def _ldl(m: ExprMatrix) -> Pair:
    return _pair(_call('ldl', _matrix(m)))


def _qr(m: ExprMatrix) -> Pair:
    return _pair(_call('qr', _matrix(m)))


def _congruence(m: ExprMatrix) -> Pair:
    return _pair(_call('congruence_diagonalize', _matrix(m)))


def _inertia(m: ExprMatrix) -> tuple[int, ...]:
    return _numbers(_call('inertia', _matrix(m)))


def _smith_of(found: Basic) -> SmithDecomposition:
    s, u, v = found.args
    return SmithDecomposition(_read(s), _read(u), _read(v))


def _smith(m: ExprMatrix, v: Optional[Symbol] = None) -> SmithDecomposition:
    return _smith_of(_call('smith_normal_form', _matrix(m), *_variable(v)))


def _hermite(m: ExprMatrix, v: Optional[Symbol] = None) -> Pair:
    return _pair(_call('hermite_normal_form', _matrix(m), *_variable(v)))


def _popov(m: ExprMatrix, v: Symbol) -> Pair:
    return _pair(_call('popov_form', _matrix(m), v))


def _is_unimodular(m: ExprMatrix, v: Optional[Symbol] = None) -> bool:
    return str(_call('is_unimodular', _matrix(m), *_variable(v))) == 'True'


def _frobenius(m: ExprMatrix) -> Pair:
    return _pair(_call('frobenius_form', _matrix(m)))


def _invariant_factors(m: ExprMatrix, v: Symbol) -> list[Expr]:
    return [_expr(f) for f in _call('invariant_factors', _matrix(m), v).args]


def _is_similar(m: ExprMatrix, n: ExprMatrix) -> bool:
    return str(_call('is_similar', _matrix(m), _matrix(n))) == 'True'


def _answer(operation: str, found: Basic) -> Answer:
    if operation == 'is_diagonalizable':
        return str(found) == 'True'
    if operation == 'smith_normal_form':
        return _smith_of(found)
    return None if found == NONE else _pair(found)


def _parametric_cases(m: ExprMatrix, operation: str, x: Optional[Symbol] = None) -> list[tuple[Boolean, Answer]]:
    cases: list[tuple[Boolean, Answer]] = []
    for case in _call('parametric_cases', Symbol(operation), _matrix(m), *_variable(x)).args:
        condition, answer = case.args
        assert isinstance(condition, Boolean)
        cases.append((condition, _answer(operation, answer)))
    return cases


# ---------------------------------------------------------------------------
# the Python regression tests with the functions of the port

_FUNCTIONS: dict[str, Callable[..., object]] = {
    'decompositions.pivoted_ldl': _pivoted_ldl, 'decompositions.lu': _lu, 'decompositions.ldl': _ldl,
    'decompositions.qr': _qr, 'decompositions.congruence_diagonalize': _congruence, 'decompositions.inertia': _inertia,
    'normalforms.smith_normal_form': _smith, 'normalforms.hermite_normal_form': _hermite,
    'normalforms.popov_form': _popov, 'normalforms.is_unimodular': _is_unimodular,
    'normalforms.frobenius_form': _frobenius, 'normalforms.invariant_factors': _invariant_factors,
    'normalforms.is_similar': _is_similar, 'parametric.parametric_cases': _parametric_cases}

CASES: list[tuple[str, str]] = [
    ('test_noon_MN', 'test_' + name) for name in (
        'pivoted_ldl_without_leading_pivot pivoted_ldl_of_floats_multiplies_back pivoted_ldl_random '
        'pivoted_ldl_symbolic_at_parameter_values smith_and_hermite_over_the_integers '
        'smith_and_hermite_over_the_gaussian_integers euclidean_forms_random normal_forms_with_kernels '
        'parametric_normal_forms decompositions_take_proved_zeros_as_zeros').split()
] + [('test_decompositions', 'test_kernels_with_relations'), ('test_normalforms', 'test_smith_form_known')]


@pytest.mark.parametrize('module, name', CASES, ids=[name for _, name in CASES])
def test_known(module: str, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    known = importlib.import_module('sympy_extras.matrices.tests.' + module)
    for place, function in _FUNCTIONS.items():
        owner, attribute = place.split('.')
        # (the tests import some of the functions themselves, when they run)
        monkeypatch.setattr(importlib.import_module('sympy_extras.matrices.' + owner), attribute, function)
        if hasattr(known, attribute):
            monkeypatch.setattr(known, attribute, function)
    getattr(known, name)()


# ---------------------------------------------------------------------------
# the answers of the two compared

def _outcome(f: Callable[[], object]) -> str:
    """The text of the answer, or the name of the error."""
    try:
        return repr(f())
    except (NotImplementedError, ValueError) as error:
        assert 'not ported' not in str(error), error
        return type(error).__name__


def _shown(d: SmithDecomposition) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix]:
    return d.S, d.U, d.V


def _hermitian(rnd: random.Random, n: int, pool: Sequence[Expr]) -> ExprMatrix:
    upper = {(i, j): rnd.choice(pool) for i in range(n) for j in range(i, n)}
    return ExprMatrix(n, n, [upper[min(i, j), max(i, j)] for i in range(n) for j in range(n)])


_ZERO: Expr = sin(t)**2 + cos(t)**2 - 1
_POOLS: dict[str, list[Expr]] = {
    'rational': [Integer(0), Integer(0), Integer(1), Integer(-2), Integer(3), Rational(1, 2)],
    'symbolic': [Integer(0), Integer(0), Integer(1), a, b, a + 1, a*b],
    'float': [Float(v) for v in (0.0, 0.0, 1.0, -2.5, 1e-18, 3e-9, 7.25, -1e-12, 0.1)],
    'float and symbol': [Float(0.0), Float(1.5), Float(-1e-9), a],
    'kernels': [Integer(0), Integer(1), _ZERO, _ZERO + 1, sin(t), exp(t)]}


@pytest.mark.parametrize('kind', list(_POOLS))
def test_decompositions_agree(kind: str) -> None:
    rnd = random.Random(320)
    for _ in range(6 if kind == 'kernels' else 20):
        m = _hermitian(rnd, rnd.randint(1, 3 if kind == 'kernels' else 4), _POOLS[kind])
        assert _outcome(lambda: _pivoted_ldl(m)) == _outcome(lambda: dc.pivoted_ldl(m)), m
        assert _outcome(lambda: _lu(m)) == _outcome(lambda: dc.lu(m)), m
        assert _outcome(lambda: _ldl(m)) == _outcome(lambda: dc.ldl(m)), m
        assert _outcome(lambda: _congruence(m)) == _outcome(lambda: dc.congruence_diagonalize(m)), m


def test_hermitian_matrices_of_gaussian_numbers_agree() -> None:
    for m in (ExprMatrix.from_rows([[0, 1 + I], [1 - I, 0]]),
              ExprMatrix.from_rows([[0, I, 2], [-I, 0, 1 - I], [2, 1 + I, 0]]),
              ExprMatrix.from_rows([[Float(1e-20), Float(1.0)*I], [-Float(1.0)*I, Float(1e-20)]]),
              ExprMatrix.from_rows([[0, 1 + I], [1 + I, 0]]), ExprMatrix.from_rows([[0, 1, 2]])):
        assert _outcome(lambda: _pivoted_ldl(m)) == _outcome(lambda: dc.pivoted_ldl(m)), m


@pytest.mark.parametrize('gaussian', [False, True])
def test_euclidean_forms_agree(gaussian: bool) -> None:
    rnd = random.Random(321)
    pool: list[Expr] = [Integer(v) for v in (0, 0, 1, -1, 2, -3, 4, 6, -8, 12)]
    if gaussian:
        pool += [I, 1 + I, 2 - 3*I, -1 + 2*I, 3*I]
    for _ in range(30):
        rows, cols = rnd.randint(1, 4), rnd.randint(1, 4)
        m = ExprMatrix(rows, cols, [rnd.choice(pool) for _ in range(rows*cols)])
        assert _shown(_smith(m)) == _shown(nf.smith_normal_form(m)), m
        assert _hermite(m) == nf.hermite_normal_form(m), m
        assert _outcome(lambda: _is_unimodular(m)) == _outcome(lambda: nf.is_unimodular(m)), m


def test_entries_which_are_not_integers_agree() -> None:
    rows: list[list[Expr]] = [[x, Integer(1)], [Rational(1, 2), Integer(1)], [sqrt(Integer(2)), Integer(1)], [I/2, Integer(1)],
                              [I*sqrt(Integer(2)), Integer(1)], [Float(0.5), Integer(1)], [Float(2.0), Integer(4)]]
    for row in rows:
        m = ExprMatrix.from_rows([row])
        assert _outcome(lambda: _shown(_smith(m))) == _outcome(lambda: _shown(nf.smith_normal_form(m))), m
        assert _outcome(lambda: _hermite(m)) == _outcome(lambda: nf.hermite_normal_form(m)), m


def test_forms_with_kernels_agree() -> None:
    matrices = [
        ExprMatrix.from_rows([[x - sin(t), 0], [0, x - cos(t)]]), ExprMatrix.from_rows([[_ZERO*x**2 + x, 1], [0, x]]),
        ExprMatrix.from_rows([[_ZERO*x + 1, x], [x, sin(t)]]), ExprMatrix.from_rows([[_ZERO*x**3 + x, 1], [x**2, x + 1]]),
        ExprMatrix.from_rows([[_ZERO, _ZERO*x], [0, _ZERO]]), ExprMatrix.from_rows([[exp(t)*x + 1, x**2, 1]])]
    for m in matrices:
        assert _outcome(lambda: _shown(_smith(m, x))) == _outcome(lambda: _shown(nf.smith_normal_form(m, x))), m
        assert _outcome(lambda: _hermite(m, x)) == _outcome(lambda: nf.hermite_normal_form(m, x)), m
        assert _outcome(lambda: _popov(m, x)) == _outcome(lambda: nf.popov_form(m, x)), m
    squares = [ExprMatrix.from_rows([[cos(t), -sin(t)], [sin(t), cos(t)]]), ExprMatrix.from_rows([[_ZERO + 1, 0], [0, 1]]),
               ExprMatrix.from_rows([[exp(t), 1], [0, exp(t)]]), ExprMatrix.eye(2)]
    for m in squares:
        assert _outcome(lambda: _frobenius(m)) == _outcome(lambda: nf.frobenius_form(m)), m
        assert _outcome(lambda: _invariant_factors(m, x)) == _outcome(lambda: nf.invariant_factors(m, x)), m
        for n in squares:
            assert _outcome(lambda: _is_similar(m, n)) == _outcome(lambda: nf.is_similar(m, n)), (m, n)


def _text(cases: Sequence[tuple[Boolean, object]]) -> list[tuple[str, str]]:
    return [(str(condition), repr(_shown(answer) if isinstance(answer, SmithDecomposition) else answer))
            for condition, answer in cases]


def test_parametric_forms_agree() -> None:
    matrices = [
        ExprMatrix.from_rows([[x - a, 0], [0, x - 1]]), ExprMatrix.from_rows([[a*x + 1, x], [x, a]]),
        ExprMatrix.from_rows([[a*x**2 + 1, x], [x**2, a]]), ExprMatrix.from_rows([[x - a, 1, 0], [0, x - b, 0]])]
    for m in matrices:
        assert _text(_parametric_cases(m, 'smith_normal_form', x)) == _text(parametric_cases(m, 'smith_normal_form', x=x)), m
        assert _text(_parametric_cases(m, 'hermite_normal_form', x)) == \
            _text(parametric_cases(m, 'hermite_normal_form', x=x)), m
        assert _text(_parametric_cases(m, 'popov_form', x)) == _text(parametric_cases(m, 'popov_form', x=x)), m


def test_parametric_diagonalisations_agree() -> None:
    matrices = [
        ExprMatrix.from_rows([[a, 0], [0, b]]), ExprMatrix.from_rows([[a, 1], [0, 1]]), ExprMatrix.from_rows([[1, a], [0, 1]]),
        ExprMatrix.from_rows([[a, -1, -3], [0, 2, -1], [a, -1, 0]]), ExprMatrix.from_rows([[0, 1], [a, 0]])]
    for m in matrices:
        assert _text(_parametric_cases(m, 'frobenius_form')) == _text(parametric_cases(m, 'frobenius_form')), m
    for m in matrices[:3] + matrices[4:]:
        assert _text(_parametric_cases(m, 'is_diagonalizable')) == _text(parametric_cases(m, 'is_diagonalizable')), m
        assert _text(_parametric_cases(m, 'diagonalize')) == _text(parametric_cases(m, 'diagonalize')), m


def test_repeated_eigenvalues_which_are_not_rational_have_their_cases() -> None:
    # sqrt(2) twice, with two eigenvectors at b = 0 only (eigen._repeated_eigenvalue_parts)
    m = ExprMatrix.from_rows([[0, 2, b, 0], [1, 0, 0, b], [0, 0, 0, 2], [0, 0, 1, 0]])
    found = _text(_parametric_cases(m, 'is_diagonalizable'))
    assert found == _text(parametric_cases(m, 'is_diagonalizable')) == [('Eq(b, 0)', 'True'), ('Ne(b, 0)', 'False')]


def test_gaussian_entries_are_refused_by_the_cases() -> None:
    # the CoercionFailed of the factorisation of the characteristic polynomial escaped
    m = ExprMatrix.from_rows([[I*a, 1], [0, 1]])
    for f in (lambda: _parametric_cases(m, 'jordan_form'), lambda: parametric_cases(m, 'jordan_form')):
        with pytest.raises(NotImplementedError):
            f()
