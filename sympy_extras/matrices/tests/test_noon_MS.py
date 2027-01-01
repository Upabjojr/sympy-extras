"""Regression tests of the noon round, task MS: the singular value
decomposition of matrices of several algebraic numbers (radicals, nested
and complex radicals, ``CRootOf``, ``IndexedRoot``), of numbers which are
not algebraic (``pi``, ``E``), of matrices with denominators which have
symbols and with ``exp(I*x)``. Each of them was refused before.

Every decomposition is checked at 50 digits in a context of its own:
``U*S*V^*`` is the matrix, the columns of ``U`` and ``V`` are orthonormal
(the Hermitian product), the singular values are those of mpmath, and,
for a matrix of numbers, in decreasing order."""
from __future__ import annotations

from typing import Mapping, Optional

import mpmath
import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.functions import exp, log
from sympy_extras.matrices import ExprMatrix
from sympy_extras.matrices.linalg import conjugate_transpose
from sympy_extras.matrices.svd import singular_values, svd
from sympy_extras.matrices.svd_numberfield import number_field_matrix, real_embeddings, real_field_svd
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.complexrootof import rootof

_context = mpmath.MPContext()
_context.dps = 60
_TOLERANCE = _context.mpf(10)**-50

R = ExprMatrix.from_rows
two, three, six = Integer(2), Integer(3), Integer(6)
x = Symbol('x')


def _number(e: Expr) -> mpmath.mpc:
    value = e.evalf(70)
    real, imaginary = value.as_real_imag()
    real, imaginary = real.evalf(70), imaginary.evalf(70)
    assert not real.free_symbols and not imaginary.free_symbols, e
    return _context.mpc(_context.mpf(str(real)), _context.mpf(str(imaginary)))


def _numeric(X: ExprMatrix, rule: dict[Basic, Basic]) -> mpmath.matrix:
    return _context.matrix([[_number(X[i, j].subs(rule)) for j in range(X.cols)] for i in range(X.rows)])


def _check(M: ExprMatrix, values: Optional[Mapping[Symbol, Expr]] = None, sorted_values: bool = True) -> None:
    """The decomposition of ``M`` holds at the ``values`` of its symbols."""
    points = [values] if values is not None else [{}]
    U, S, V = svd(M)
    assert U.rows == M.rows and V.rows == M.cols and U.cols == S.rows == S.cols == V.cols, M
    for point in points:
        rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
        a = _numeric(M, rule)
        size = S.rows
        if size == 0:
            assert all(abs(a[i, j]) < _TOLERANCE for i in range(M.rows) for j in range(M.cols)), M
            continue
        u, s, v = _numeric(U, rule), _numeric(S, rule), _numeric(V, rule)
        diagonal = [s[i, i] for i in range(size)]
        assert all(abs(s[i, j]) < _TOLERANCE for i in range(size) for j in range(size) if i != j), M
        assert all(abs(d.imag) < _TOLERANCE and d.real > -_TOLERANCE for d in diagonal), (M, diagonal)
        if sorted_values:
            assert all(d.real >= e.real - _TOLERANCE for d, e in zip(diagonal, diagonal[1:])), (M, diagonal)
        expected = sorted(_context.svd_c(a, compute_uv=False), reverse=True)
        found = sorted((d.real for d in diagonal), reverse=True)
        assert all(abs(f - e) < _TOLERANCE for f, e in zip(found, expected)), (M, point)
        assert all(abs(e) < _TOLERANCE for e in expected[size:]), (M, point)
        assert _context.mnorm(u*s*v.H - a, 1) < _TOLERANCE, (M, point)
        identity = _context.eye(size)
        assert _context.mnorm(u.H*u - identity, 1) < _TOLERANCE, (M, point)
        assert _context.mnorm(v.H*v - identity, 1) < _TOLERANCE, (M, point)


def test_several_radicals() -> None:
    # refused before: "one real algebraic number"
    _check(R([[sqrt(two), sqrt(three)], [1, sqrt(two)]]))
    _check(R([[sqrt(two), sqrt(six)], [sqrt(three), 1]]))
    _check(R([[sqrt(two), 1, 0], [sqrt(three), 1, 1], [0, 1, sqrt(two) + sqrt(three)]]))
    _check(R([[two**Rational(1, 4), sqrt(two)], [1, 0]]))
    _check(R([[rootof(x**3 - x - 1, 0), sqrt(two)], [1, 1]]))
    _check(R([[indexed_root(x**3 - 3*x + 1, x, 1), sqrt(three)], [2, 0]]))


def test_cube_roots_and_nested_radicals() -> None:
    _check(R([[two**Rational(1, 3), 1], [0, 1]]))
    _check(R([[sqrt(1 + sqrt(two)), 1], [0, 1]]))


def test_radicals_with_i() -> None:
    # the Hermitian product: M = U*S*V^*
    _check(R([[sqrt(two), I], [1, 1]]))
    _check(R([[I*sqrt(two), 1], [0, 1]]))
    _check(R([[sqrt(two), I, 1], [1, sqrt(two)*I, 0]]))
    _check(R([[1/sqrt(two), I/sqrt(two)], [I/sqrt(two), 1/sqrt(two)]]))


def test_complex_radicals() -> None:
    # the real and imaginary parts of (-2)**(1/3) and sqrt(1 + I) are real radicals
    _check(R([[(-two)**Rational(1, 3), 1], [0, 1]]))
    _check(R([[sqrt(1 + I), 1], [1, 2]]))


def test_rank_deficient_and_rectangular_with_radicals() -> None:
    _check(R([[sqrt(two), 2], [1, sqrt(two)], [2, 2*sqrt(two)]]))
    _check(R([[1, I*sqrt(two)], [sqrt(three), I*sqrt(six)]]))
    _check(R([[sqrt(two), 0, 0], [0, 0, sqrt(two)], [0, sqrt(two), 0]]))
    assert svd(R([[sqrt(two), 2], [1, sqrt(two)], [2, 2*sqrt(two)]]))[1].shape == (1, 1)


def test_a_root_which_is_not_real_is_refused() -> None:
    # its real and imaginary parts are not written in real radicals: the field would be of twice the degree
    with pytest.raises(NotImplementedError, match='algebraic numbers'):
        svd(R([[rootof(x**3 - x - 1, 1), 1], [1, 2]]))


def test_numbers_which_are_not_algebraic() -> None:
    # refused before: the numbers are symbols for the decomposition, whose cases are decided at them
    _check(R([[pi, 1], [0, 1]]))
    _check(R([[pi, E], [1, 2]]))
    _check(R([[pi, 2*pi], [1, 2]]))
    _check(R([[pi, I], [0, sqrt(two)]]))
    _check(R([[log(two), 1, 0], [0, 1, pi]]))
    _check(R([[pi, 1], [1, 1/pi]]))
    _check(R([[pi*I, 1], [1, 0]]))
    assert svd(R([[pi, 1], [1, 1/pi]]))[1] == R([[(1 + pi**2)/pi]])
    # in decreasing order, by certified comparisons
    assert svd(R([[3, 0], [0, pi]])) == (R([[0, 1], [1, 0]]), R([[pi, 0], [0, 3]]), R([[0, 1], [1, 0]]))


def test_denominators_with_symbols() -> None:
    # refused before: "polynomials in the symbols"; M = (sign(d)*U)*(S/|d|)*V^* for N = d*M
    a, b = Symbol('a'), Symbol('b')
    values = [Rational(1, 3), Rational(-7, 5), Integer(2), Integer(-3), Integer(1), Integer(-1)]
    for M in [R([[1/a, 1, 0], [0, 1, a], [1, 0, 1]]), R([[1/a, 0], [0, 2]]), R([[1/a, I], [0, 1]])]:
        for value in values:
            _check(M, {a: value}, sorted_values=False)
    for value in values[:4]:
        _check(R([[a/(a - 1), 1], [0, 1/(a + 1)]]), {a: value}, sorted_values=False)
        _check(R([[1/a, 1/b]]), {a: value, b: Rational(5, 2)}, sorted_values=False)
    p = Symbol('p', positive=True)
    # the sign of the denominator is known: no sqrt(p**2)
    U, S, V = svd(R([[1/p, 0], [0, 1/p]]))
    assert S == R([[1/p, 0], [0, 1/p]]) and U == V == R([[1, 0], [0, 1]])


def test_exponential_of_i_x() -> None:
    # exp(I*x) = cos(x) + I*sin(x) for a real x: refused before, as not known to be real
    t = Symbol('t', real=True)
    M = R([[exp(I*t), t], [0, 1]])
    for value in [Rational(1, 3), Rational(-7, 5), Integer(2), Integer(0)]:
        _check(M, {t: value}, sorted_values=False)
    _check(R([[exp(I), 1], [0, 1]]))


def test_expressions_not_known_to_be_real_are_refused() -> None:
    # the formulas of two columns and of the rank 1 took 1/sqrt(x) for a real number: wrong at x < 0
    y = Symbol('y')
    zero, one = Integer(0), Integer(1)
    refused: list[list[list[Expr]]] = [[[1/sqrt(y), one], [zero, one]], [[1/sqrt(y), 2/sqrt(y)]],
                                       [[sqrt(y), one], [one, zero]]]
    for rows in refused:
        with pytest.raises(NotImplementedError, match='not known to be real'):
            svd(R(rows))
    p = Symbol('p', positive=True)
    _check(R([[1/sqrt(p), 1], [0, 1]]), {p: Rational(1, 3)}, sorted_values=False)
    # singular_values: sqrt(y + 1) for [[sqrt(y), 1]], not real at y < -1 (the singular value is sqrt(|y| + 1))
    refused = [[[sqrt(y), one]], [[1/sqrt(y), 2/sqrt(y)]], [[log(y), one], [zero, one]]]
    for rows in refused:
        with pytest.raises(NotImplementedError, match='not known to be real'):
            singular_values(R(rows))
    assert singular_values(R([[sqrt(p), 1]])) == [sqrt(p + 1)]


def test_number_field_matrix() -> None:
    found = number_field_matrix(R([[sqrt(two), sqrt(three)], [I, 1]]))
    assert found is not None
    N, field = found
    assert len(field.polynomial) == 5 and len(field.embeddings) == 1
    _check(R([[sqrt(two), sqrt(three)], [I, 1]]))
    # a matrix over the rational numbers and I has no field of its own, pi is not algebraic
    assert number_field_matrix(R([[1, I]])) is None and number_field_matrix(R([[pi, 1]])) is None
    with pytest.raises(NotImplementedError):
        number_field_matrix(R([[rootof(x**3 - x - 1, 1)]]))


def test_real_field_svd_with_i() -> None:
    a = Symbol('a')
    decompositions = real_field_svd(R([[a, I]]), real_embeddings(a**2 - 2, a))
    assert [d[1] for d in decompositions] == [R([[sqrt(three)]]), R([[sqrt(three)]])]
    for (U, S, V), value in zip(decompositions, [-sqrt(two), sqrt(two)]):
        product = (U*S*conjugate_transpose(V)).applyfunc(expand)
        assert product == R([[value, I]])
