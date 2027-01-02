"""Regression tests of batch 40, task B40M: the singular value
decomposition of numbers with a complex denominator (``1/(1 + I*pi)``)
and its singular values in decreasing order with a symbol
(``ordered=True``); elementary divisors of matrices of functions of one
angle, of ``pi`` and ``E`` and of radicals; the spectral operations over
the number field of one real algebraic number (``CRootOf``,
``2*cos(2*pi/9)``), and the cases of :func:`parametric_cases` at such
numbers and for entries with ``I``. Each of them was refused, or missed
a case, before.

The decompositions are checked at 50 digits: ``U*S*V^*`` is the matrix,
the columns of ``U`` and ``V`` are orthonormal, the singular values are
those of mpmath, in decreasing order."""
from __future__ import annotations

from typing import Optional

import mpmath
import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import And, Or, false, true
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne
from sympy_extras.functions import cos, cosh, exp, log, sin
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.eigen import eigenvectors, is_diagonalizable, jordan_form
from sympy_extras.matrices.normalforms import elementary_divisors
from sympy_extras.matrices.parametric import parametric_cases
from sympy_extras.matrices.svd import svd
from sympy_extras.polys.complexrootof import ComplexRootOf, rootof

_context = mpmath.MPContext()
_context.dps = 60
_TOLERANCE = _context.mpf(10)**-45

R = ExprMatrix.from_rows
a, b, t, x = Symbol('a'), Symbol('b'), Symbol('t'), Symbol('x')


def _number(e: Expr) -> mpmath.mpc:
    value = e.evalf(70)
    real, imaginary = value.as_real_imag()
    real, imaginary = real.evalf(70), imaginary.evalf(70)
    assert not real.free_symbols and not imaginary.free_symbols, e
    return _context.mpc(_context.mpf(str(real)), _context.mpf(str(imaginary)))


def _holds(condition: Basic, point: dict[Basic, Basic]) -> bool:
    """A condition at a point, by its numerical value."""
    if condition == true or condition == false:
        return condition == true
    if isinstance(condition, (And, Or)):
        values = [_holds(c, point) for c in condition.args]
        return all(values) if isinstance(condition, And) else any(values)
    lhs, rhs = condition.args
    assert isinstance(lhs, Expr) and isinstance(rhs, Expr)
    left, right = _number(_at(lhs, point)), _number(_at(rhs, point))
    if isinstance(condition, (Eq, Ne)):
        return (abs(left - right) < _TOLERANCE) == isinstance(condition, Eq)
    if isinstance(condition, Le):
        return bool(left.real <= right.real)
    if isinstance(condition, Lt):
        return bool(left.real < right.real)
    if isinstance(condition, Ge):
        return bool(left.real >= right.real)
    assert isinstance(condition, Gt), condition
    return bool(left.real > right.real)


def _at(e: Basic, point: dict[Basic, Basic]) -> Expr:
    """``e`` at the point: each ``Piecewise`` its branch there, the
    roots of polynomials left alone."""
    if isinstance(e, ComplexRootOf):
        return e
    if e in point:
        value = point[e]
        assert isinstance(value, Expr)
        return value
    if isinstance(e, Piecewise):
        for branch in e.args:
            value, condition = branch.args
            if _holds(condition, point):
                assert isinstance(value, Expr)
                return _at(value, point)
        raise AssertionError('no branch of %s' % (e,))
    if not e.args:
        assert isinstance(e, Expr)
        return e
    found = e.func(*[_at(argument, point) for argument in e.args])
    assert isinstance(found, Expr)
    return found


def _numeric(X: ExprMatrix, point: dict[Basic, Basic]) -> mpmath.matrix:
    return _context.matrix([[_number(_at(X[i, j], point)) for j in range(X.cols)] for i in range(X.rows)])


def _check(M: ExprMatrix, decomposition: tuple[ExprMatrix, ExprMatrix, ExprMatrix],
           point: Optional[dict[Basic, Basic]] = None) -> None:
    """``M = U*S*V^*`` at the point, orthonormal columns, the singular
    values of mpmath in decreasing order."""
    at: dict[Basic, Basic] = {} if point is None else point
    U, S, V = decomposition
    m = _numeric(M, at)
    u, s, v = _numeric(U, at), _numeric(S, at), _numeric(V, at)
    size = S.rows
    diagonal = [s[i, i] for i in range(size)]
    assert all(abs(s[i, j]) < _TOLERANCE for i in range(size) for j in range(size) if i != j), (M, at)
    assert all(abs(d.imag) < _TOLERANCE and d.real > -_TOLERANCE for d in diagonal), (M, at)
    assert all(d.real >= e.real - _TOLERANCE for d, e in zip(diagonal, diagonal[1:])), (M, at, diagonal)
    expected = sorted(_context.svd_c(m, compute_uv=False), reverse=True)
    assert all(abs(d.real - e) < _TOLERANCE for d, e in zip(diagonal, expected)), (M, at)
    assert all(abs(e) < _TOLERANCE for e in expected[size:]), (M, at)
    assert _context.mnorm(u*s*v.H - m, 1) < _TOLERANCE, (M, at)
    identity = _context.eye(size)
    assert _context.mnorm(u.H*u - identity, 1) < _TOLERANCE, (M, at)
    assert _context.mnorm(v.H*v - identity, 1) < _TOLERANCE, (M, at)


def test_svd_of_numbers_with_a_complex_denominator() -> None:
    # refused before ("not polynomial"): 1 + I*pi is made real, (1 - I*pi)/(1 + pi**2)
    for M in (R([[1/(1 + I*pi), 1], [0, 1]]), R([[pi/(1 + I*pi), 1], [0, 1]]), R([[1/(1 + I*pi)]]),
              R([[1/(1 + I*pi), 1/(2 - I*pi)], [0, 1]]), R([[1/(log(Integer(2)) + I), pi], [1, 0]]),
              R([[1/(cos(Integer(1)) - I*pi), 1], [0, 1]])):
        _check(M, svd(M))
    assert svd(R([[1/(1 + I*pi)]]))[1] == R([[1/sqrt(1 + pi**2)]])


_SAMPLES: list[Expr] = [Rational(-7, 2), Integer(-3), Integer(-2), Rational(-3, 2), Integer(-1), Rational(-1, 2),
                        Integer(0), Rational(1, 3), Integer(1), Rational(3, 2), Integer(2), Rational(5, 2), Integer(4),
                        sqrt(Integer(2)), -sqrt(Integer(2)), sqrt(Integer(3)), Integer(10)]


def test_svd_ordered_singular_values() -> None:
    # without ordered=True the singular values of [[a, 0], [0, 2]] are sqrt(a**2), 2 at every a
    M = R([[a, 0], [0, 2]])
    decomposition = svd(M, ordered=True)
    assert decomposition[1][0, 0] == Piecewise((2, Eq(a, 0)), (sqrt(a**2), a <= -2), (2, a <= 2), (sqrt(a**2), True))
    for matrix in (M, R([[a, 1], [1, a]]), R([[a, 0, 0], [0, 1, 0], [0, 0, 2]]), R([[a, I], [0, 1]]),
                   R([[1/(a + 3), 0], [0, 1]]), R([[a**2 - 2, 0], [0, 1]]), R([[a, 0, 1], [0, 1, a]]),
                   R([[I*a, 0], [0, 1]]), R([[a, 0, 0], [0, 1, 1], [0, 1, 2]])):
        decomposition = svd(matrix, ordered=True)
        for value in _SAMPLES:
            if value != -3:
                _check(matrix, decomposition, {a: value})
    # the points of the cases of the decomposition: a real root of a cubic
    matrix = R([[a**3 - a - 1, 0], [0, 1]])
    decomposition = svd(matrix, ordered=True)
    for value in (Rational(-1, 2), Integer(1), Rational(27, 20), rootof(a**3 - a - 1, 0), rootof(a**3 - a - 2, 0)):
        _check(matrix, decomposition, {a: value})


def test_svd_ordered_refusals() -> None:
    # two symbols; an entry which is not a rational function; more than eight crossings
    for matrix in (R([[a, 0], [0, b]]), R([[exp(a), 0], [0, 2]]), R([[a*(a - 1)*(a - 2)*(a - 3)*(a - 4), 0], [0, 1]])):
        with pytest.raises(NotImplementedError, match='order of the singular values'):
            svd(matrix, ordered=True)


def test_elementary_divisors_of_functions_and_numbers() -> None:
    # refused before by _characteristic_factors ("not rational functions of symbols, I and roots of rationals")
    assert elementary_divisors(R([[cos(t), -sin(t)], [sin(t), cos(t)]]), x) == [(x**2 - 2*x*cos(t) + 1, 1)]
    assert elementary_divisors(R([[sin(t), 1], [0, sin(t)]]), x) == [(x - sin(t), 2)]
    assert elementary_divisors(R([[exp(t), 1], [0, exp(-t)]]), x) == [(x - exp(t), 1), (x - exp(-t), 1)]
    assert elementary_divisors(R([[pi, 1, 0], [0, pi, 0], [0, 0, E]]), x) == [(x - E, 1), (x - pi, 2)]
    assert elementary_divisors(R([[0, a], [1, 0]]), x) == [(x**2 - a, 1)]
    cube_root = Integer(2)**Rational(1, 3)
    assert elementary_divisors(R([[cube_root, 1], [0, cube_root]]), x) == [(x - cube_root, 2)]
    assert elementary_divisors(R([[sin(t), 1], [0, sin(2*t)]]), x) == [(x - sin(t), 1), (x - 2*sin(t)*cos(t), 1)]


def test_elementary_divisors_over_an_extension_are_refused() -> None:
    # cos(t) is not a rational function of cos(2*t): the divisors over QQ(cos(t), cos(2*t)) are not those over
    # QQ(tan(t/2))
    for matrix in (R([[cos(t), 1], [0, cos(2*t)]]), R([[cosh(t), 1], [0, cosh(2*t)]]),
                   R([[sin(t), 1], [0, cos(2*t)]])):
        with pytest.raises(NotImplementedError, match='extension'):
            elementary_divisors(matrix, x)


def test_spectral_operations_over_one_real_algebraic_number() -> None:
    # refused before: "not rational functions of symbols, I and roots of rationals"
    r = rootof(a**3 - a - 1, 0)
    c = 2*cos(2*pi/9)
    assert jordan_form(R([[r, 1], [0, r**3 - 1]]))[1] == R([[r, 1], [0, r]])
    assert not is_diagonalizable(R([[c, 1], [0, c**3 - 2*c + 1]]))
    for M in (R([[r, 1], [r**2, 2]]), R([[0, -r], [1, 0]]), R([[sin(pi/7), 1], [1, -sin(pi/7)]])):
        m = _numeric(M, {})
        assert is_diagonalizable(M)
        assert sum(k for _, k, _ in eigenvectors(M)) == 2
        for value, _, vectors in eigenvectors(M):
            for vector in vectors:
                v = _numeric(vector, {})
                assert _context.mnorm(m*v - _number(value)*v, 1) < _TOLERANCE
        P, J = jordan_form(M)
        p, j = _numeric(P, {}), _numeric(J, {})
        assert _context.mnorm(m*p - p*j, 1) < _TOLERANCE and abs(_context.det(p)) > _TOLERANCE


def test_parametric_cases_at_real_algebraic_numbers() -> None:
    # the case at the real root of a**3 - a - 1 was missing: [(Ne(a**3 - a - 1, 0), True)]
    r = rootof(a**3 - a - 1, 0)
    assert parametric_cases(R([[a, 1], [0, a**3 - 1]]), 'is_diagonalizable') == [(Eq(a, r), False), (Ne(a, r), True)]
    found = parametric_cases(R([[a, 1], [0, a**3 - 2*a + 1]]), 'is_diagonalizable')
    assert [answer for _, answer in found] == [False, False, False, True]
    assert found[0][0] == Eq(a, -2*cos(pi/9))


def test_parametric_cases_with_i() -> None:
    # NotImplementedError before: "the cases need entries rational in the parameters"
    assert parametric_cases(R([[I*a, 1], [0, 1]]), 'is_diagonalizable') == [(true, True)]
    assert parametric_cases(R([[I*a, 1], [0, I]]), 'is_diagonalizable') == [(Eq(a, 1), False), (Ne(a, 1), True)]
    assert parametric_cases(R([[I*a, 1], [1, a]]), 'rank') == [(true, 2)]
    found = parametric_cases(R([[a - I, 1], [1, a + I]]), 'rank')
    assert found == [(Eq(a, 0), 1), (Ne(a, 0), 2)]
