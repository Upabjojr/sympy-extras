"""Linear differential-algebraic equations with constant coefficients,
solved through the core-nilpotent decomposition of the pencil.

A system `A y' + B y = f(x)` with constant square matrices `A`, `B` is a
*differential-algebraic* equation when `A` is singular: some of the
equations contain no derivative. The pencil `\\lambda A + B` is *regular*
when `\\det(\\lambda A + B)` is not identically zero; then for a scalar
`\\lambda` with `\\det(\\lambda A + B) \\ne 0` the system is equivalent to

.. math::

    \\hat A y' + (I - \\lambda \\hat A) y = \\hat f, \\qquad
    \\hat A = (\\lambda A + B)^{-1} A, \\quad \\hat f = (\\lambda A + B)^{-1} f.

The **core-nilpotent decomposition** of `\\hat A` (its Drazin
decomposition) is a change of basis `T` with

.. math::

    T^{-1} \\hat A T = \\begin{pmatrix} C & 0 \\\\ 0 & N \\end{pmatrix},

`C` invertible and `N` nilpotent of index `k` (the *index* of the
differential-algebraic equation); the columns of `T` span the range and
the null space of `\\hat A^{k}`. In the coordinates `y = T z` the system
splits into

* a regular part `C z_1' + (I - \\lambda C) z_1 = g_1`, an ordinary linear
  system with constant coefficients solved by the matrix exponential,
  whose solutions carry the free constants;
* a nilpotent part `N z_2' + (I - \\lambda N) z_2 = g_2`, which has the
  unique solution
  `z_2 = \\sum_{i=0}^{k-1} (-Q N)^i Q\\, g_2^{(i)}` with
  `Q = (I - \\lambda N)^{-1}`, obtained by substituting the equation into
  itself `k` times (the nilpotent part isolates the purely algebraic
  constraints, which involve derivatives of the right-hand side up to
  order `k - 1`).

The matrix exponential `e^{M x}` is computed by Putzer's algorithm: with
the eigenvalues `\\lambda_1, \\dots, \\lambda_n` of `M` (repeated by their
multiplicities), `e^{M x} = \\sum_{k=0}^{n-1} r_{k+1}(x) P_k` where
`P_0 = I`, `P_k = \\prod_{j=1}^{k} (M - \\lambda_j I)`, `r_1 = e^{\\lambda_1 x}`
and `r_{k+1}(x) = \\int_0^x e^{\\lambda_{k+1}(x - s)} r_k(s)\\, ds`, sums of
polynomials times exponentials integrated in closed form. For a real
matrix the complex exponentials are then written with sines and cosines.

With parameters in the matrices, the exponential and the general
solution get ``Piecewise`` cases at the isolated values of the parameters
where the generic forms are undefined or the general solution loses a
constant (two eigenvalues meeting, a resonance of the right-hand side),
computed again there and checked by substitution
(:mod:`sympy_extras.solvers._special_values`); a value where the regular
part of the pencil shrinks (``a y' + y = 0`` at ``a = 0``) gets none.

SymPy's ``dsolve`` handles systems of ordinary differential equations
only (`A` invertible); a singular `A` is rejected.

The module imports no SymPy: the matrices are
:class:`~sympy_extras.matrices.dense.ExprMatrix` of core expressions, the
linear algebra (reduced row echelon forms, ranks, null spaces, inverses,
determinants) is exact Gaussian elimination with the native ``cancel``,
the eigenvalues are the native polynomial
:func:`~sympy_extras.polys.polyroots.roots` and the results are put in
shape by the native ``simplify``. The integration comes from the native
indefinite integration
(:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`): the antiderivatives
of the particular solution of the regular part when the integrand is not
a sum of powers of the variable (an unevaluated
:class:`~sympy_extras.integrals.integral.Integral` when none is found).
The face :mod:`sympy_extras.solvers.dae_sympy` keeps the old API on SymPy
matrices.

References
==========

.. [Campbell] S. L. Campbell, Singular Systems of Differential Equations,
   Pitman (1980), chapter 2.
.. [Kunkel] P. Kunkel, V. Mehrmann, Differential-Algebraic Equations:
   Analysis and Numerical Solution, EMS (2006), chapter 2 (the
   Weierstrass canonical form).
.. [Putzer] E. J. Putzer, Avoiding the Jordan canonical form in the
   discussion of linear systems with constant coefficients, The American
   Mathematical Monthly 73 (1966).
"""
from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import AppliedUndef, Derivative, count_ops, diff
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import I, Integer
from sympy_extras.core.power import pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.sorting import ordered
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, exp
from sympy_extras.functions.elementary.trigonometric import Cos
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.functions import _with_parameter_cases
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.simplify import simplify

from .charpit import _power_antiderivative, _replaced

__all__ = ['core_nilpotent_decomposition', 'dae_index', 'dsolve_dae', 'dae_matrices', 'check_dae', 'DAESolution',
           'matrix_exponential']


# ---------------------------------------------------------------------------
# exact linear algebra on matrices of expressions

def _normal(e: Expr) -> Expr:
    """``e`` as a rational function in lowest terms (``cancel``)."""
    return cancel(e)


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is zero: in lowest terms for a rational function
    (a symbol is not zero, as in SymPy's matrices), by ``simplify`` for
    the other expressions."""
    c = _normal(e)
    if c == 0:
        return True
    if c.is_rational_function() is True:
        return False
    return simplify(c) == 0


def _block(M: ExprMatrix, rows: range, cols: range) -> ExprMatrix:
    """The submatrix of the rows and columns of the ranges."""
    return ExprMatrix(len(rows), len(cols), [M[i, j] for i in rows for j in cols])


def _hstack(columns: Sequence[ExprMatrix], rows: int) -> ExprMatrix:
    """The columns side by side (``rows`` rows)."""
    return ExprMatrix(rows, len(columns), [c[i, 0] for i in range(rows) for c in columns])


def _vstack(top: ExprMatrix, bottom: ExprMatrix) -> ExprMatrix:
    return ExprMatrix(top.rows + bottom.rows, top.cols if top.rows else bottom.cols,
                      list(top.entries) + list(bottom.entries))


def _product(A: ExprMatrix, B: ExprMatrix) -> ExprMatrix:
    """``A*B`` with the entries in lowest terms."""
    return (A * B).applyfunc(_normal)


def _rref(M: ExprMatrix) -> tuple[ExprMatrix, list[int]]:
    """The reduced row echelon form of ``M`` and its pivot columns."""
    rows = [[M[i, j] for j in range(M.cols)] for i in range(M.rows)]
    pivots: list[int] = []
    r = 0
    for j in range(M.cols):
        if r == len(rows):
            break
        pivot = next((i for i in range(r, len(rows)) if not _is_zero(rows[i][j])), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        inverse = pow(rows[r][j], Integer(-1))
        rows[r] = [_normal(e * inverse) for e in rows[r]]
        for i in range(len(rows)):
            if i != r and not _is_zero(rows[i][j]):
                factor = rows[i][j]
                rows[i] = [_normal(a - factor * b) for a, b in zip(rows[i], rows[r])]
        pivots.append(j)
        r += 1
    return ExprMatrix(M.rows, M.cols, [_cleaned(e) for row in rows for e in row]), pivots


def _cleaned(e: Expr) -> Expr:
    return Integer(0) if _is_zero(e) else e


def _rank(M: ExprMatrix) -> int:
    return len(_rref(M)[1])


def _columnspace(M: ExprMatrix) -> list[ExprMatrix]:
    """The columns of ``M`` at the pivots of its echelon form (a basis
    of its range, as SymPy's ``columnspace``)."""
    _, pivots = _rref(M)
    return [_block(M, range(M.rows), range(j, j + 1)) for j in pivots]


def _nullspace(M: ExprMatrix) -> list[ExprMatrix]:
    """A basis of the null space of ``M``: one vector for each free
    column of the reduced echelon form, ``1`` there (as SymPy's
    ``nullspace``)."""
    R, pivots = _rref(M)
    basis: list[ExprMatrix] = []
    for free in (j for j in range(M.cols) if j not in pivots):
        entries: list[Expr] = [Integer(0)] * M.cols
        entries[free] = Integer(1)
        for i, j in enumerate(pivots):
            entries[j] = -R[i, free]
        basis.append(ExprMatrix.column(entries))
    return basis


def _inverse(M: ExprMatrix) -> ExprMatrix:
    """The inverse of a square matrix by Gauss-Jordan elimination;
    ``ValueError`` when it is singular."""
    n = M.rows
    augmented = ExprMatrix(n, 2 * n, [e for i in range(n) for e in
                                      list(M.row(i)) + [Integer(1) if i == j else Integer(0) for j in range(n)]])
    R, pivots = _rref(augmented)
    if pivots[:n] != list(range(n)):
        raise ValueError("the matrix is not invertible")
    return _block(R, range(n), range(n, 2 * n))


def _determinant(M: ExprMatrix) -> Expr:
    """The determinant by Gaussian elimination, in lowest terms."""
    rows = [[M[i, j] for j in range(M.cols)] for i in range(M.rows)]
    n = len(rows)
    result: Expr = Integer(1)
    for j in range(n):
        pivot = next((i for i in range(j, n) if not _is_zero(rows[i][j])), None)
        if pivot is None:
            return Integer(0)
        if pivot != j:
            rows[j], rows[pivot] = rows[pivot], rows[j]
            result = -result
        result = _normal(result * rows[j][j])
        inverse = pow(rows[j][j], Integer(-1))
        for i in range(j + 1, n):
            factor = _normal(rows[i][j] * inverse)
            rows[i] = [_normal(a - factor * b) for a, b in zip(rows[i], rows[j])]
    return result


def _power(M: ExprMatrix, k: int) -> ExprMatrix:
    result = ExprMatrix.eye(M.rows)
    for _ in range(k):
        result = _product(result, M)
    return result


def _charpoly(M: ExprMatrix, t: Symbol) -> Expr:
    """``det(t I - M)`` by the Faddeev-LeVerrier recurrence."""
    n = M.rows
    coefficients: list[Expr] = [Integer(1)]
    current = ExprMatrix.zeros(n, n)
    for k in range(1, n + 1):
        current = _product(M, current + ExprMatrix.eye(n) * coefficients[-1])
        trace = add(*[current[i, i] for i in range(n)])
        coefficients.append(_normal(-trace / Integer(k)))
    return add(*[mul(c, pow(t, Integer(n - i))) for i, c in enumerate(coefficients)])


def _eigenvalues(M: ExprMatrix) -> list[Expr]:
    """The eigenvalues of ``M`` repeated by their multiplicities, equal
    ones together; ``NotImplementedError`` when the characteristic
    polynomial has roots which are not found."""
    t = Dummy('t')
    numerator, _ = fraction(together(_charpoly(M, t)))
    found = roots(Poly(numerator, t))
    if not isinstance(found, dict) or sum(found.values()) != M.rows:
        raise NotImplementedError("the eigenvalues of %s are not found" % (M,))
    values: list[Expr] = []
    for value in ordered(list(found)):
        assert isinstance(value, Expr)
        values.extend([value] * found[value])
    return values


#: a sum of polynomials times exponentials: the exponent ``mu`` to the
#: coefficients of the powers ``x**j`` (lowest first) of its polynomial
ExponentialPolynomial = dict[Expr, list[Expr]]


def _add_term(target: ExponentialPolynomial, mu: Expr, j: int, c: Expr) -> None:
    coefficients = target.setdefault(mu, [])
    while len(coefficients) <= j:
        coefficients.append(Integer(0))
    coefficients[j] = _normal(coefficients[j] + c)


def _convolution(r: ExponentialPolynomial, lam: Expr) -> ExponentialPolynomial:
    """``int_0^x exp(lam (x - s)) r(s) ds``."""
    result: ExponentialPolynomial = {}
    for mu, coefficients in r.items():
        d = _normal(mu - lam)
        for j, c in enumerate(coefficients):
            if _is_zero(c):
                continue
            if _is_zero(d):
                _add_term(result, lam, j + 1, c / Integer(j + 1))
                continue
            # int_0^x s**j exp(d s) ds
            #   = exp(d x) sum_i (-1)**i j!/(j - i)! x**(j - i)/d**(i + 1) - (-1)**j j!/d**(j + 1)
            for i in range(j + 1):
                coefficient = Integer((-1) ** i * factorial(j) // factorial(j - i))
                _add_term(result, mu, j - i, c * coefficient * pow(d, Integer(-(i + 1))))
            _add_term(result, lam, 0, -c * Integer((-1) ** j * factorial(j)) * pow(d, Integer(-(j + 1))))
    return result


def matrix_exponential(M: ExprMatrix, x: Symbol) -> ExprMatrix:
    """``exp(M*x)`` for a constant square matrix ``M``, by Putzer's
    algorithm (see the module); ``NotImplementedError`` when the
    eigenvalues of ``M`` are not found.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices.dense import ExprMatrix
    >>> from sympy_extras.solvers.dae import matrix_exponential
    >>> x = Symbol('x')
    >>> matrix_exponential(ExprMatrix.from_rows([[1, 1], [0, 1]]), x)
    ExprMatrix([[exp(x), x*exp(x)], [0, exp(x)]])
    >>> matrix_exponential(ExprMatrix.from_rows([[0, 1], [-1, 0]]), x)[0, 0]
    exp(I*x)/2 + exp(-I*x)/2

    With parameters in ``M``, an entry which the generic form leaves
    undefined where two eigenvalues meet gets a ``Piecewise`` case for
    that value, the exponential computed again there (as
    :func:`~sympy_extras.matrices.functions.matrix_exp` does):

    >>> a = Symbol('a')
    >>> matrix_exponential(ExprMatrix.from_rows([[a, 1], [0, 0]]), x)[0, 1]
    Piecewise((x, Eq(a, 0)), (exp(a*x)/a - 1/a, True))
    """
    n = M.rows
    if M.cols != n:
        raise ValueError("a square matrix is expected, got shape %s" % (M.shape,))
    if n == 0:
        return ExprMatrix.zeros(0, 0)
    return _with_parameter_cases(M, _putzer(M, x), [x], lambda N: matrix_exponential(N, x))


def _putzer(M: ExprMatrix, x: Symbol) -> ExprMatrix:
    """``exp(M*x)`` by Putzer's algorithm, for generic values of the
    parameters of ``M``."""
    n = M.rows
    eigenvalues = _eigenvalues(M)
    r: ExponentialPolynomial = {eigenvalues[0]: [Integer(1)]}
    P = ExprMatrix.eye(n)
    # the entries as exponent -> polynomial coefficients
    entries: list[ExponentialPolynomial] = [{} for _ in range(n * n)]
    for k in range(n):
        if k:
            P = _product(P, M - ExprMatrix.eye(n) * eigenvalues[k - 1])
            r = _convolution(r, eigenvalues[k])
        for index, p in enumerate(P.entries):
            if _is_zero(p):
                continue
            for mu, coefficients in r.items():
                for j, c in enumerate(coefficients):
                    _add_term(entries[index], mu, j, c * p)
    result: list[Expr] = []
    for entry in entries:
        terms: list[Expr] = []
        for mu, coefficients in entry.items():
            polynomial = add(*[mul(c, pow(x, Integer(j))) for j, c in enumerate(coefficients)])
            if not _is_zero(polynomial):
                terms.append(mul(polynomial, exp(mul(mu, x))))
        result.append(add(*terms))
    return ExprMatrix(n, n, result)


# ---------------------------------------------------------------------------
# the decomposition and the solver

def _index_of_nilpotency(M: ExprMatrix) -> int:
    """The smallest ``k`` with ``rank(M**k) == rank(M**(k + 1))``."""
    n = M.rows
    power = ExprMatrix.eye(n)
    previous = n
    for k in range(n + 1):
        current = _rank(power)
        if current == previous and k > 0:
            return k - 1
        previous = current
        power = _product(power, M)
    return n


def core_nilpotent_decomposition(M: ExprMatrix) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix, int]:
    """The core-nilpotent (Drazin) decomposition of a square matrix:
    ``T``, ``C``, ``N`` and the index ``k`` with ``T**-1 * M * T`` block
    diagonal with blocks ``C`` (invertible) and ``N`` (nilpotent,
    ``N**k == 0``, ``N**(k-1) != 0``); ``k`` is ``0`` when ``M`` is
    invertible.

    Examples
    ========

    >>> from sympy_extras.matrices.dense import ExprMatrix
    >>> from sympy_extras.solvers.dae import core_nilpotent_decomposition
    >>> T, C, N, k = core_nilpotent_decomposition(ExprMatrix.from_rows([[1, 1], [0, 0]]))
    >>> T, C, N, k
    (ExprMatrix([[1, -1], [0, 1]]), ExprMatrix([[1]]), ExprMatrix([[0]]), 1)
    """
    if M.rows != M.cols:
        raise ValueError("a square matrix is expected, got shape %s" % (M.shape,))
    n = M.rows
    k = _index_of_nilpotency(M)
    power = _power(M, k)
    core_columns = _columnspace(power)
    null_columns = _nullspace(power)
    if len(core_columns) + len(null_columns) != n:
        raise ValueError("the range and the null space of M**k do not span the space")
    T = _hstack(core_columns + null_columns, n)
    r = len(core_columns)
    block = _product(_product(_inverse(T), M), T)
    C = _block(block, range(r), range(r))
    N = _block(block, range(r, n), range(r, n))
    return T, C, N, k


def _regular_lambda(A: ExprMatrix, B: ExprMatrix) -> Optional[Integer]:
    """An integer ``lambda`` with ``det(lambda*A + B) != 0``, or ``None``
    for a singular pencil (the determinant is a polynomial in ``lambda``
    of degree at most ``n``, so ``n + 1`` values suffice)."""
    for value in range(A.rows + 1):
        candidate = Integer(value)
        if not _is_zero(_determinant(A * candidate + B)):
            return candidate
    return None


def dae_index(A: ExprMatrix, B: ExprMatrix) -> int:
    """The index of the regular pencil ``lambda*A + B``: the index of
    nilpotency of the nilpotent part of ``(lambda*A + B)**-1 * A``
    (``0`` for an ordinary differential equation).

    Examples
    ========

    >>> from sympy_extras.matrices.dense import ExprMatrix
    >>> from sympy_extras.solvers.dae import dae_index
    >>> dae_index(ExprMatrix.from_rows([[1, 0], [0, 0]]), ExprMatrix.from_rows([[0, 1], [1, 0]]))
    2
    >>> dae_index(ExprMatrix.eye(2), ExprMatrix.from_rows([[0, 1], [1, 0]]))
    0
    """
    value = _regular_lambda(A, B)
    if value is None:
        raise ValueError("the pencil lambda*A + B is singular")
    return _index_of_nilpotency(_product(_inverse(A * value + B), A))


class DAESolution:
    """The general solution of ``A y' + B y = f``.

    Attributes
    ==========

    solution : ExprMatrix
        The column of the components of ``y``, in the free constants.
    constants : list of Symbols
        The free constants (as many as the dimension of the regular part).
    index : int
        The index of the pencil.
    """

    def __init__(self, solution: ExprMatrix, constants: list[Symbol], index: int) -> None:
        self.solution: Final[ExprMatrix] = solution
        self.constants: Final[list[Symbol]] = constants
        self.index: Final[int] = index

    def __repr__(self) -> str:
        return "DAESolution(%s, constants=%s, index=%s)" % (self.solution, self.constants, self.index)


def _integrate(e: Expr, x: Symbol) -> Expr:
    """An antiderivative of ``e``: term by term for a sum of powers of
    ``x``, by SymPy's ``integrate`` otherwise (an unevaluated integral
    when it finds none)."""
    native = _power_antiderivative(e, x)
    if native is not None:
        return native
    from sympy_extras.integrals.indefinite import closed_antiderivative
    from sympy_extras.integrals.integral import Integral
    found = closed_antiderivative(e, x, cases=True)
    return Integral(e, x) if found is None else found


def _real_exponential(M: ExprMatrix, x: Symbol) -> ExprMatrix:
    """``exp(M*x)`` with the complex exponentials of a real matrix written
    with sines and cosines (with the cases of the parameters of ``M``,
    which the solution keeps where its integrals are found: those
    :func:`_parameter_cases` adds are bounded by a budget, and the
    exponential is the cheaper place)."""
    result = matrix_exponential(M, x)
    if all((e * x).is_extended_real is not False for e in M.entries):
        result = result.applyfunc(_trigonometric_form)
    return result


def _trigonometric_form(e: Expr) -> Expr:
    """``e`` with its exponentials written with sines and cosines, or
    hyperbolic sines and cosines: simplified when ``I`` is left (the
    complex exponentials of a real matrix), the shorter of the two forms
    otherwise (``simplify`` took the hyperbolic forms back to the
    exponentials in seconds for each entry: the exponential of a 3x3
    system with the eigenvalues 0, 32/9 and -32/9 spent twenty of its
    twenty-three seconds so)."""
    rewritten = e.rewrite(Cos)
    if rewritten.has(I):
        return simplify(rewritten)
    return rewritten if _size(rewritten) <= _size(e) else e


def _size(e: Expr) -> int:
    counted = count_ops(e, visual=False)
    return counted.p if isinstance(counted, Integer) else 0


def _simplified(e: Expr, constants: Sequence[Symbol]) -> Expr:
    """``simplify`` on the coefficient of each constant of a component
    of the solution, linear in them, and on the rest, apart (the
    simplification of the whole sum grows faster than its size: the
    components of a 3x3 system whose eigenvalues are radicals in a
    parameter took seven seconds each); ``simplify`` on the whole when
    ``e`` is not linear in the constants."""
    present = [c for c in constants if e.has(c)]
    if not present:
        return _tidied(e)
    zero: dict[Basic, Basic] = {c: Integer(0) for c in present}
    coefficients = [e.diff(c) for c in present]
    if any(coefficient.has(*present) for coefficient in coefficients):
        return _tidied(e)
    rest = _replaced(e, zero)
    return add(*[mul(c, _tidied(coefficient)) for c, coefficient in zip(present, coefficients)], _tidied(rest))


#: the size (``count_ops``) of a part of a component of the solution from
#: which ``simplify`` is not called on it
_SIMPLIFY_SIZE: Final = 150


def _tidied(e: Expr) -> Expr:
    """``simplify`` on ``e``, or, from the size :data:`_SIMPLIFY_SIZE` on,
    the common factors of its terms taken out over a common denominator
    (the parts of a 3x3 system whose eigenvalues are radicals of a
    quartic in a parameter were 230 operations long, and ``simplify``
    spent three seconds on each to shorten them less than
    ``factor_terms`` did in a twentieth of a second)."""
    size = _size(e)
    if size < _SIMPLIFY_SIZE:
        return simplify(e)
    shorter = factor_terms(together(e))
    return shorter if _size(shorter) < size else e


def _constants(count: int, taken: set[Basic]) -> list[Symbol]:
    result: list[Symbol] = []
    i = 1
    while len(result) < count:
        c = Symbol('C%d' % i)
        if c not in taken:
            result.append(c)
        i += 1
    return result


def dsolve_dae(A: ExprMatrix, B: ExprMatrix, f: Optional[ExprMatrix], x: Symbol) -> DAESolution:
    """The general solution of ``A y' + B y = f(x)`` with constant square
    matrices ``A`` and ``B`` (``f`` a column of functions of ``x``, or
    ``None`` for the homogeneous system).

    ``ValueError`` is raised when the pencil is singular (the system has
    either no solution or infinitely many for some right-hand sides).

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.matrices.dense import ExprMatrix
    >>> from sympy_extras.solvers.dae import dsolve_dae
    >>> x = Symbol('x')
    >>> A = ExprMatrix.from_rows([[1, 0], [0, 0]])
    >>> B = ExprMatrix.from_rows([[0, -1], [1, 0]])          # y1' = y2, y1 = sin(x)
    >>> result = dsolve_dae(A, B, ExprMatrix.column([0, sin(x)]), x)
    >>> result.solution, result.constants, result.index
    (ExprMatrix([[sin(x)], [cos(x)]]), [], 2)
    >>> result = dsolve_dae(A, ExprMatrix.from_rows([[0, 0], [1, -1]]), None, x)
    >>> result.solution                                      # y1' = 0, y1 = y2
    ExprMatrix([[C1], [C1]])
    """
    n = A.rows
    if A.shape != (n, n) or B.shape != (n, n):
        raise ValueError("square matrices of the same size are expected")
    if f is not None and f.shape != (n, 1):
        raise ValueError("the right-hand side must be a column of length %d" % n)
    if any(x in e.free_symbols for e in A.entries + B.entries):
        raise ValueError("the coefficients must be constant")
    value = _regular_lambda(A, B)
    if value is None:
        raise ValueError("the pencil lambda*A + B is singular")
    P = _inverse(A * value + B)
    A_hat = _product(P, A)
    f_hat = P * f if f is not None else ExprMatrix.zeros(n, 1)
    T, C, N, k = core_nilpotent_decomposition(A_hat)
    r = C.rows
    g = _inverse(T) * f_hat
    g1, g2 = _block(g, range(r), range(1)), _block(g, range(r, n), range(1))
    taken: set[Basic] = set()
    if f is not None:
        for e in f_hat.entries:
            taken |= e.free_symbols
    constants = _constants(r, taken)
    # regular part: z1' = M z1 + h with M = -C**-1 (I - lambda C)
    z1 = ExprMatrix.zeros(0, 1)
    if r:
        C_inv = _inverse(C)
        M = -_product(C_inv, ExprMatrix.eye(r) - C * value)
        h = C_inv * g1
        Phi = _real_exponential(M, x)
        Phi_inv = _real_exponential(-M, x)
        particular = Phi_inv * h
        integrals = ExprMatrix.column([_integrate(e, x) for e in particular.entries])
        z1 = (Phi * (ExprMatrix.column(constants) + integrals)).applyfunc(lambda e: _simplified(e, constants))
    # nilpotent part: z2 = sum_i (-Q N)**i Q g2**(i)
    m = n - r
    z2 = ExprMatrix.zeros(m, 1)
    if m:
        Q = _inverse(ExprMatrix.eye(m) - N * value)
        step = ExprMatrix.eye(m)
        derivative = g2
        for _ in range(k):
            z2 = z2 + step * Q * derivative
            step = _product(step, -_product(Q, N))
            derivative = derivative.diff(x)
        z2 = z2.applyfunc(simplify)
    z = _vstack(z1, z2)
    y = (T * z).applyfunc(lambda e: _simplified(e, constants))
    return DAESolution(_parameter_cases(A, B, f, x, y, constants), constants, k)


def _parameter_cases(A: ExprMatrix, B: ExprMatrix, f: Optional[ExprMatrix], x: Symbol, y: ExprMatrix,
                     constants: list[Symbol]) -> ExprMatrix:
    """The solution ``y`` of ``A y' + B y = f`` with a case for each
    isolated value of the parameters of the system at which it is
    undefined or no longer general (its Jacobian matrix with respect to
    the constants losing its rank), the system solved again there with
    as many constants (a point where the regular part shrinks, a singular
    perturbation such as ``a y' + y = 0`` at ``a = 0``, gets no case) and
    its solution checked by substitution."""
    from ._special_values import (_function_cases, _generic, defined_equation, nonsingular_at_samples,
                                  solves_identically, vector_solution_cases)
    found: set[Symbol] = set()
    for e in list(A.entries) + list(B.entries) + (list(f.entries) if f is not None else []):
        found |= {s for s in e.free_symbols if isinstance(s, Symbol) and s != x}
    parameters = sorted(found, key=lambda s: s.name)
    if not parameters:
        return y
    n = A.rows
    r = len(constants)

    def replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
        value = e._xreplace_evaluated(rule)
        if not isinstance(value, Expr):
            raise TypeError("%s is not an expression" % (value,))
        return value

    def at(point: dict[Symbol, Expr]) -> tuple[ExprMatrix, ExprMatrix, Optional[ExprMatrix]]:
        rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
        return (A.applyfunc(lambda e: replaced(e, rule)), B.applyfunc(lambda e: replaced(e, rule)),
                f.applyfunc(lambda e: replaced(e, rule)) if f is not None else None)

    def defined(point: dict[Symbol, Expr]) -> bool:
        A_at, B_at, f_at = at(point)
        entries = list(A_at.entries) + list(B_at.entries) + (list(f_at.entries) if f_at is not None else [])
        return all(defined_equation(e, x) for e in entries)

    def solve_at(point: dict[Symbol, Expr]) -> Optional[list[Expr]]:
        A_at, B_at, f_at = at(point)
        S = dsolve_dae(A_at, B_at, f_at, x)
        if len(S.constants) != r:
            return None
        rename: dict[Basic, Basic] = {c: d for c, d in zip(S.constants, constants)}
        solution = [replaced(e, rename) for e in S.solution.entries]
        generic = ExprMatrix.column([_generic(e) for e in solution])
        residual = A_at * generic.diff(x) + B_at * generic
        if f_at is not None:
            residual = residual - f_at
        if not all(solves_identically(e.doit(), x) for e in residual.entries):
            return None
        if r:
            jacobian = [[e.diff(c) for c in constants] for e in generic.entries]
            if not any(nonsingular_at_samples([jacobian[i] for i in chosen], x)
                       for chosen in combinations(range(n), r)):
                return None
        return solution

    cases = vector_solution_cases(list(y.entries), constants, parameters, x, solve_at, defined)
    if len(cases) == 1:
        return y
    return ExprMatrix.column([_function_cases([(components[i], condition) for components, condition in cases])
                              for i in range(n)])


def _row(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        return equation.lhs - equation.rhs
    if not isinstance(equation, Expr):
        raise TypeError("an equation or an expression is expected, got %s" % (equation,))
    return equation


def dae_matrices(equations: Sequence[Basic], functions: Sequence[AppliedUndef]
                 ) -> tuple[ExprMatrix, ExprMatrix, ExprMatrix, Symbol]:
    """The matrices ``A``, ``B`` and the column ``f`` of a system of linear
    equations with constant coefficients in the functions and their first
    derivatives, ``A y' + B y = f``.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.solvers.dae import dae_matrices
    >>> x = Symbol('x')
    >>> y1, y2 = Function('y1')(x), Function('y2')(x)
    >>> A, B, f, _ = dae_matrices([Eq(y1.diff(x), y2), Eq(y1, sin(x))], [y1, y2])
    >>> A, B, f
    (ExprMatrix([[1, 0], [0, 0]]), ExprMatrix([[0, -1], [1, 0]]), ExprMatrix([[0], [sin(x)]]))
    """
    if not functions:
        raise ValueError("no unknown function")
    x_ = functions[0].args[0]
    if not isinstance(x_, Symbol):
        raise ValueError("the functions must depend on a symbol")
    x = x_
    derivatives = [Dummy('d%d' % i) for i in range(len(functions))]
    values = [Dummy('u%d' % i) for i in range(len(functions))]
    first: dict[Basic, Basic] = {diff(fn, x): d for fn, d in zip(functions, derivatives)}
    functions_rule: dict[Basic, Basic] = {fn: u for fn, u in zip(functions, values)}
    unknowns: list[Symbol] = []
    unknowns.extend(derivatives)
    unknowns.extend(values)
    zero: dict[Basic, Basic] = {s: Integer(0) for s in unknowns}
    n = len(functions)
    A_entries: list[Expr] = []
    B_entries: list[Expr] = []
    rhs: list[Expr] = []
    for equation in equations:
        # the other derivatives are looked for before the functions are
        # replaced (a derivative of a symbol would evaluate to 0)
        replaced = _replaced(_row(equation), first)
        if replaced.has(Derivative):
            raise ValueError("%s is not linear in the functions and their first derivatives" % (equation,))
        replaced = _replaced(replaced, functions_rule)
        if any(replaced.has(fn) for fn in functions):
            raise ValueError("%s is not linear in the functions and their first derivatives" % (equation,))
        coefficients = [diff(replaced, s) for s in unknowns]
        constant = _replaced(replaced, zero)
        if any(c.has(*unknowns) for c in coefficients) or constant.has(*unknowns):
            raise ValueError("%s is not linear in the functions and their first derivatives" % (equation,))
        A_entries.extend(coefficients[:n])
        B_entries.extend(coefficients[n:])
        rhs.append(-constant)
    rows = len(rhs)
    A, B = ExprMatrix(rows, n, A_entries), ExprMatrix(rows, n, B_entries)
    if any(x in e.free_symbols for e in A.entries + B.entries):
        raise ValueError("the coefficients must be constant")
    return A, B, ExprMatrix.column(rhs), x


def check_dae(A: ExprMatrix, B: ExprMatrix, f: Optional[ExprMatrix], y: ExprMatrix, x: Symbol) -> bool:
    """Whether ``y`` solves ``A y' + B y = f``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sin, cos
    >>> from sympy_extras.matrices.dense import ExprMatrix
    >>> from sympy_extras.solvers.dae import check_dae
    >>> x = Symbol('x')
    >>> A, B = ExprMatrix.eye(2), ExprMatrix.from_rows([[0, -1], [1, 0]])
    >>> check_dae(A, B, None, ExprMatrix.column([cos(x), -sin(x)]), x)
    True
    """
    residual = A * y.diff(x) + B * y - (f if f is not None else ExprMatrix.zeros(A.rows, 1))
    return all(_vanishes(e.doit()) for e in residual.entries)


def _vanishes(e: Expr) -> bool:
    """Whether ``simplify`` makes ``e`` zero, as given or with its
    hyperbolic and trigonometric functions written as exponentials (the
    native antiderivative of ``exp(x)*sinh(x)`` is ``exp(2*x)/4 - x/2``,
    and the residual mixing both forms simplifies to zero only so)."""
    if simplify(e) == 0:
        return True
    return simplify(e.rewrite(Exp)) == 0
