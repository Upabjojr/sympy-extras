r"""Functions of matrices: the exponential, symbolic powers, and any
function given by an expression.

For a matrix $A$ with characteristic polynomial $\chi = \prod_\lambda (x
- \lambda)^{m_\lambda}$ and a function $f$ with enough derivatives at the
eigenvalues,

.. math:: f(A) = \sum_{\lambda} \sum_{j=0}^{m_\lambda - 1}
          f^{(j)}(\lambda)\, C_{\lambda, j}, \qquad
          C_{\lambda, j} = \frac{(A - \lambda)^j}{j!}\, E_\lambda,

where $E_\lambda$ is the projector on the generalised eigenspace of
$\lambda$ along the others; the $C_{\lambda, j}$ are the *component
matrices* of $A$, which do not depend on $f$ [1]_, [2]_. The projector is
a polynomial in $A$: with $\chi = (x - \lambda)^m c(x)$ and $v\, c \equiv
1 \pmod{(x - \lambda)^m}$, $E_\lambda = (v c)(A)$.

As for the eigenvectors (:mod:`sympy_extras.matrices.eigen`), the
components are computed once for all the roots of an irreducible factor
$g$ of $\chi$, in the field $K[t]/(g)$ where $t$ is such a root: their
entries are polynomials in $t$ over the field $K$ of the entries. No
matrix of eigenvectors is inverted and no expression in radicals is
tested for zero; the eigenvalues are substituted at the end.

:func:`matrix_exp` writes the pair of complex eigenvalues of a quadratic
factor with rational coefficients with cosines and sines.

**Floating point entries** are the rational numbers they store (see
:mod:`sympy_extras.matrices.linalg`): ``f(M)`` is computed exactly and its
numbers are written back as floats. A value (``exp(M)``, ``M**5``) has the
precision of the entries. A closed form in a parameter (``M**n``,
``exp(t*M)``) is a sum over the eigenvalues whose terms cancel where the
eigenvalues are close (the components divide by their differences), so its
floats carry *guard digits*: as many more as the cancellation can cost,
``log10`` of the sum of the norms of the component matrices
(:func:`float_guard_digits`), so that the closed form evaluated at a value
of the parameter has the precision of the entries again
(sympy/sympy#32190 MX1: ``M**n`` at ``n = 5`` was 79.5 where ``M**5`` is
80).

With symbols in the entries the components are those of generic values
of the symbols: they divide by the differences of the eigenvalues, which
vanish at the isolated values where two eigenvalues meet. ``f(M)`` is
defined there all the same, and each entry which the generic form leaves
undefined at such a value gets a ``Piecewise`` case for it, the function
of the matrix at that value computed again
(:mod:`sympy_extras._special_values`, as for the integrals and the
differential equations): ``exp(t*M)`` for ``M = [[a, 1], [0, 0]]`` has
the entry ``(exp(a*t) - 1)/a`` with the case ``t`` at ``a = 0``.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices import ExprMatrix
>>> from sympy_extras.matrices.functions import matrix_exp, matrix_power, matrix_function
>>> t, n, x = Symbol('t'), Symbol('n'), Symbol('x')
>>> matrix_exp(ExprMatrix.from_rows([[0, 1], [-1, 0]]), t)
ExprMatrix([[cos(t), sin(t)], [-sin(t), cos(t)]])
>>> matrix_exp(ExprMatrix.from_rows([[1, 1], [0, 1]]), t)
ExprMatrix([[exp(t), t*exp(t)], [0, exp(t)]])
>>> matrix_power(ExprMatrix.from_rows([[2, 1], [0, 2]]), n)
ExprMatrix([[2**n, 2**n*n/2], [0, 2**n]])
>>> matrix_function(ExprMatrix.from_rows([[4, 0], [0, 9]]), x**2 + 1/x, x)
ExprMatrix([[65/4, 0], [0, 730/9]])
>>> a = Symbol('a')
>>> matrix_exp(ExprMatrix.from_rows([[a, 1], [0, 0]]), t)
ExprMatrix([[exp(a*t), Piecewise((t, Eq(a, 0)), (exp(a*t)/a - 1/a, True))], [0, 1]])

References
==========

.. [1] F. R. Gantmacher, *The Theory of Matrices*, vol. 1, Chelsea, 1959,
       Chapter V (functions of matrices, the components of a matrix).
.. [2] N. J. Higham, *Functions of Matrices: Theory and Computation*,
       SIAM, 2008, Sections 1.2 and 1.2.2 (the Jordan and the polynomial
       interpolation definitions).
"""
from __future__ import annotations

import math
from typing import Callable, Final, Optional, Sequence, TypeVar

from sympy_extras._numeric import reliable_complex
from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand_all
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, number_from_fraction
from sympy_extras.core.power import pow, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import cos, exp, sin
from sympy_extras.functions.elementary.piecewise import PairLike, piecewise
from sympy_extras.polys import densearith, euclidtools
from sympy_extras.polys.domains.quotientfield import QuotientField

from .dense import ExprMatrix
from .domainmatrix import DomainMatrix
from .eigen import (_Field, _FunctionField, _GaussianField, _RationalField, _characteristic_factors, _coefficients, _column,
                    _extension, _fresh_symbol, _roots_in_radicals, _shifted)
from .linalg import (_PolynomialLift, _complex_lift, _square, _with_parameter_cases, approximate_matrix, exact_matrix,
                     float_precision, inverse, normal)

__all__ = ['MatrixComponents', 'matrix_components', 'matrix_function', 'matrix_exp', 'matrix_power', 'float_guard_digits']

T = TypeVar('T')


class MatrixComponents:
    """The component matrices of the eigenvalues which are the roots of
    the irreducible ``factor`` (in ``symbol``): ``components[j]`` is
    ``C_j`` with ``symbol`` standing for the eigenvalue, and ``f(M)`` is
    the sum over the eigenvalues of ``f^(j)(eigenvalue) * C_j``."""

    __slots__ = ('factor', 'symbol', 'components')

    def __init__(self, factor: Expr, symbol: Symbol, components: Sequence[ExprMatrix]) -> None:
        self.factor: Final[Expr] = factor
        self.symbol: Final[Symbol] = symbol
        self.components: Final[tuple[ExprMatrix, ...]] = tuple(components)

    def values(self) -> Optional[list[Expr]]:
        """The roots of ``factor`` in radicals, or ``None``."""
        return _roots_in_radicals(self.factor, self.symbol)

    def __repr__(self) -> str:
        return 'MatrixComponents(%s, %r)' % (self.factor, list(self.components))


def _components(field: _Field[T], M: ExprMatrix, factors: Sequence[tuple[Expr, int]], unknown: Symbol, x: Symbol
                ) -> list[MatrixComponents]:
    K = field.domain
    n = M.rows
    # the characteristic polynomial, monic, over K
    monic: list[list[T]] = []
    characteristic = [K.one]
    for factor, multiplicity in factors:
        coefficients = [field.element(c) for c in _coefficients(factor, unknown)]
        leading = K.invert(coefficients[0])
        g = [K.mul(c, leading) for c in coefficients]
        monic.append(g)
        characteristic = densearith.dup_mul(characteristic, densearith.dup_pow(g, multiplicity, K), K)
    result: list[MatrixComponents] = []
    for (factor, multiplicity), g in zip(factors, monic):
        F: QuotientField[T] = _extension(field, factor, unknown)
        lifted = [F.from_ground(c) for c in characteristic]
        power = densearith.dup_pow([F.one, F.neg(F.generator)], multiplicity, F)
        cofactor = densearith.dup_div(lifted, power, F)[0]
        if len(cofactor) == 1:
            projector_polynomial = [F.one]
        else:
            inverse = euclidtools.dup_invert(densearith.dup_rem(cofactor, power, F), power, F)
            projector_polynomial = densearith.dup_rem(densearith.dup_mul(inverse, cofactor, F), lifted, F)
        A = DomainMatrix([[F.from_ground(field.element(e)) for e in M.row(i)] for i in range(n)], F, n)
        identity = DomainMatrix.eye(n, F)
        projector = DomainMatrix.zeros(n, n, F)
        for c in projector_polynomial:
            projector = projector * A + identity.scale(c)
        shifted = _shifted(field, F, M)
        components: list[ExprMatrix] = []
        current = projector
        for j in range(multiplicity):
            if j:
                current = (shifted * current).scale(F.invert(F.from_int(j)))
            columns = [_column(field, [current.rows[i][k] for i in range(n)], x) for k in range(n)]
            components.append(ExprMatrix(n, n, [columns[k][i, 0] for i in range(n) for k in range(n)]))
        result.append(MatrixComponents(factor.subs(unknown, x), x, components))
    return result


def matrix_components(M: ExprMatrix, x: Symbol) -> list[MatrixComponents]:
    """The component matrices, grouped by the irreducible factors of the
    characteristic polynomial (in ``x``).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.functions import matrix_components
    >>> x = Symbol('x')
    >>> matrix_components(ExprMatrix.from_rows([[1, 1], [1, 0]]), x)
    [MatrixComponents(x**2 - x - 1, [ExprMatrix([[x/5 + 2/5, 2*x/5 - 1/5], [2*x/5 - 1/5, 3/5 - x/5]])])]
    """
    unknown = _fresh_symbol(M)
    kernels, factors = _characteristic_factors(M, unknown)
    gaussian = _complex_lift(kernels)
    if gaussian is not None:
        return _components(_GaussianField(gaussian), M, factors, unknown, x)
    if kernels:
        return _components(_FunctionField(_PolynomialLift(kernels)), M, factors, unknown, x)
    return _components(_RationalField(), M, factors, unknown, x)


def _norm_at(component: ExprMatrix, symbol: Symbol, value: complex) -> float:
    """The largest sum of the absolute values of a row of the component
    (whose entries are polynomials in ``symbol``) at the numerical value
    of the eigenvalue."""
    largest = 0.0
    for i in range(component.rows):
        total = 0.0
        for e in component.row(i):
            if e == 0:
                continue
            number = 0j
            for c in (_coefficients(e, symbol) if e.has(symbol) else [e]):
                coefficient = reliable_complex(c, 20)
                if coefficient is None:
                    raise ValueError('no numerical value of the coefficient %s' % (c,))
                number = number*value + coefficient
            total += abs(number)
        largest = max(largest, total)
    return largest


def float_guard_digits(M: ExprMatrix) -> int:
    r"""The decimal digits which a closed form of a function of the matrix
    of numbers ``M`` can lose by cancellation once a value is given to its
    parameter (``M**n`` at ``n = 5``, ``exp(t*M)`` at ``t = 1``): ``ceil(log10
    kappa)`` for ``kappa`` the sum over the eigenvalues and the orders of
    the norms (the largest sum of the absolute values of a row) of the
    component matrices, and 0 when ``kappa`` is at most 10 (a digit lost is
    within the rounding of floats). The floats of a matrix are the
    rational numbers they store
    (:func:`~sympy_extras.matrices.linalg.exact_matrix`); ``ValueError`` for
    a matrix with symbols, whose cancellation depends on their values.

    For a diagonalisable matrix ``f(M)`` is the sum of the ``f(lambda)
    E_lambda`` over the eigenvalues, and the norm of ``f(M)`` is at least
    the largest ``|f(lambda)|``: the entries of the projectors
    ``E_lambda`` rounded with a relative error ``eps`` change ``f(M)`` by at
    most ``eps*kappa`` times its norm. Eigenvalues ``d`` apart have
    projectors of the size of ``1/d``: ``[[2, 1], [0, 2 + d]]`` has ``kappa``
    about ``2/d``.

    >>> from sympy_extras.core import Rational
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.functions import float_guard_digits
    >>> float_guard_digits(ExprMatrix.from_rows([[2, 1], [0, 2 + Rational(1, 10**8)]]))
    9
    >>> float_guard_digits(ExprMatrix.from_rows([[1, 2], [2, 1]]))
    0
    """
    exact = exact_matrix(M)
    if any(e.free_symbols for e in exact.entries):
        raise ValueError('a matrix with symbols: %s' % (M,))
    symbol = _fresh_symbol(exact)
    kappa = 0.0
    for group in matrix_components(exact, symbol):
        for value in _explicit_values(group):
            number = reliable_complex(value, 20)
            if number is None:
                raise ValueError('no numerical value of the eigenvalue %s' % (value,))
            for component in group.components:
                kappa += _norm_at(component, symbol, number)
    if kappa <= 10:
        return 0
    return int(math.ceil(math.log10(kappa)))


def _approximated(M: ExprMatrix, result: ExprMatrix, digits: int) -> ExprMatrix:
    """``result``, a function of the matrix of floats ``M`` computed on
    the rational numbers they store, written with floats of ``digits``
    digits, and with the guard digits of :func:`float_guard_digits` more
    when it is a closed form in a parameter of a matrix of numbers."""
    if any(e.free_symbols for e in result.entries) and not any(e.free_symbols for e in M.entries):
        digits += float_guard_digits(M)
    return approximate_matrix(result, digits)


def _explicit_values(group: MatrixComponents) -> list[Expr]:
    values = group.values()
    if values is None:
        raise NotImplementedError('the roots of %s are not expressed in radicals: see matrix_components' % (group.factor,))
    return values


def _spectral_sum(M: ExprMatrix, symbol: Symbol, derivative: Callable[[int, Expr], Expr]) -> ExprMatrix:
    """The sum over the eigenvalues of ``derivative(j, eigenvalue)`` times
    the component matrices. A component which is zero (the eigenvalue has
    a smaller index than its multiplicity) asks nothing of the function;
    ``ValueError`` when a derivative which is needed is not finite."""
    n = M.rows
    zero: Expr = Integer(0)
    total = [zero] * (n*n)
    for group in matrix_components(M, symbol):
        values = _explicit_values(group)
        for j, component in enumerate(group.components):
            if all(e == zero for e in component.entries):
                continue
            for value in values:
                scalar = derivative(j, value)
                if scalar.has(NaN, ComplexInfinity, Infinity, NegativeInfinity):
                    raise ValueError('the function is not defined on the spectrum of the matrix: its derivative of order %d '
                                     'at the eigenvalue %s is %s' % (j, value, scalar))
                matrix = component.subs(symbol, value)
                total = [a + scalar*b for a, b in zip(total, matrix.entries)]
    return ExprMatrix(n, n, [e.expand() for e in total])


def matrix_function(M: ExprMatrix, f: ExprLike, x: Symbol) -> ExprMatrix:
    """``f(M)`` for the function ``f`` given as an expression in ``x``:
    the sum over the eigenvalues of the derivatives of ``f`` there times
    the component matrices. ``NotImplementedError`` when the eigenvalues
    are not expressed in radicals, ``ValueError`` when ``f`` or one of
    the derivatives which are needed is not defined at an eigenvalue
    (``1/x`` for a singular matrix, ``sqrt(x)`` for a nilpotent one). For
    a matrix of floats, a result with a symbol of ``f`` carries the guard
    digits of :func:`float_guard_digits`.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.functions import matrix_function
    >>> x = Symbol('x')
    >>> matrix_function(ExprMatrix.from_rows([[5, 4], [4, 5]]), sqrt(x), x)     # a square root of the matrix
    ExprMatrix([[2, 1], [1, 2]])
    >>> matrix_function(ExprMatrix.from_rows([[1, 1], [0, 1]]), 1/x, x)
    ExprMatrix([[1, -1], [0, 1]])
    """
    digits = float_precision([M])
    if digits is not None:
        # exactly, for the rational numbers the floats store (see linalg)
        return _approximated(M, matrix_function(exact_matrix(M), f, x), digits)
    function = to_expr(f)
    symbol = _fresh_symbol(M)
    used = {s.name for s in function.free_symbols if isinstance(s, Symbol)}
    while symbol.name in used:
        symbol = Symbol(symbol.name + '_')
    derivatives = [function]

    def derivative(j: int, value: Expr) -> Expr:
        while len(derivatives) <= j:
            derivatives.append(derivatives[-1].diff(x))
        return derivatives[j].subs(x, value)

    return _with_parameter_cases(M, _spectral_sum(M, symbol, derivative), [x],
                                 lambda N: matrix_function(N, function, x))


def _real_exponential(group: MatrixComponents, t: Expr) -> Optional[list[Expr]]:
    """The contribution to ``exp(t*M)`` of a quadratic factor with
    rational coefficients and complex roots ``alpha +- i*beta``:
    ``2 exp(alpha t) sum_j t**j (Re C_j cos(beta t) - Im C_j sin(beta
    t))``."""
    coefficients = _coefficients(group.factor, group.symbol)
    if len(coefficients) != 3 or not all(isinstance(c, Rational) for c in coefficients):
        return None
    lead, p, q = (c.as_fraction() for c in coefficients if isinstance(c, Rational))
    p, q = p/lead, q/lead
    discriminant = q - p*p/4
    if discriminant <= 0:
        return None
    alpha = number_from_fraction(-p/2)
    beta = sqrt(number_from_fraction(discriminant))
    size = len(group.components[0].entries)
    zero: Expr = Integer(0)
    total = [zero] * size
    for j, component in enumerate(group.components):
        for index, entry in enumerate(component.entries):
            linear = _coefficients(entry, group.symbol) if entry.has(group.symbol) else [entry]
            if len(linear) > 2:
                raise ArithmeticError('a component which is not reduced: %s' % (entry,))
            c1, c0 = (linear[0], linear[1]) if len(linear) == 2 else (zero, linear[0])
            real, imaginary = c0 + c1*alpha, c1*beta
            total[index] = total[index] + 2*pow(t, Integer(j))*(real*cos(beta*t) - imaginary*sin(beta*t))
    growth = exp(alpha*t)
    return [growth*e for e in total]


def matrix_exp(M: ExprMatrix, t: ExprLike = 1) -> ExprMatrix:
    r"""The matrix exponential $e^{tM}$, the fundamental matrix of the
    system $y' = M y$. ``NotImplementedError`` when the eigenvalues are
    not expressed in radicals. For a matrix of floats, the closed form in a
    symbol ``t`` carries the guard digits of :func:`float_guard_digits`.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.functions import matrix_exp
    >>> t, a = Symbol('t'), Symbol('a')
    >>> matrix_exp(ExprMatrix.from_rows([[0, 1], [0, 0]]), t), matrix_exp(ExprMatrix.from_rows([[a, 1], [0, a]]))
    (ExprMatrix([[1, t], [0, 1]]), ExprMatrix([[exp(a), exp(a)], [0, exp(a)]]))
    >>> matrix_exp(ExprMatrix.from_rows([[1, -2], [2, 1]]), t)
    ExprMatrix([[exp(t)*cos(2*t), -exp(t)*sin(2*t)], [exp(t)*sin(2*t), exp(t)*cos(2*t)]])
    """
    digits = float_precision([M])
    if digits is not None:
        # exactly, for the rational numbers the floats store (see linalg)
        return _approximated(M, matrix_exp(exact_matrix(M), t), digits)
    time = to_expr(t)
    n = M.rows
    symbol = _fresh_symbol(M)
    used = {s.name for s in time.free_symbols if isinstance(s, Symbol)}
    while symbol.name in used:
        symbol = Symbol(symbol.name + '_')
    zero: Expr = Integer(0)
    total = [zero] * (n*n)
    numbers = all(isinstance(e, Rational) for e in M.entries)
    for group in matrix_components(M, symbol):
        real = _real_exponential(group, time) if numbers else None
        if real is not None:
            total = [a + b for a, b in zip(total, real)]
            continue
        for value in _explicit_values(group):
            growth = exp(time*value)
            for j, component in enumerate(group.components):
                scalar = pow(time, Integer(j))*growth
                matrix = component.subs(symbol, value)
                total = [a + scalar*b for a, b in zip(total, matrix.entries)]
    return _with_parameter_cases(M, ExprMatrix(n, n, [add(e) for e in expand_all(total)]), [time],
                                 lambda N: matrix_exp(N, time))


def matrix_power(M: ExprMatrix, n: ExprLike) -> ExprMatrix:
    """``M**n``. For an integer ``n`` the product itself, the power of
    the inverse when ``n`` is negative (``ValueError`` for a singular
    matrix). For a symbolic exponent ``n`` a closed form in ``n`` (valid
    for the integers ``n >= 0`` when ``M`` is invertible; with the
    eigenvalue zero the powers ``0**n`` and ``0**(n - j)`` are left as
    they are, which is right for the integers ``n`` not smaller than the
    index of that eigenvalue, and the integers ``n`` below it at which an
    entry is undefined are ``Piecewise`` cases, the power computed
    there). For another number (``1/2``) the value of
    the function ``x**n`` on the matrix, ``ValueError`` when it is not
    defined at an eigenvalue. For a matrix of floats, the closed form in a
    symbol ``n`` carries the guard digits of :func:`float_guard_digits`.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices import ExprMatrix
    >>> from sympy_extras.matrices.functions import matrix_power
    >>> n = Symbol('n')
    >>> matrix_power(ExprMatrix.from_rows([[1, 1], [0, 1]]), n), matrix_power(ExprMatrix.from_rows([[3, 0], [0, 2]]), n)
    (ExprMatrix([[1, n], [0, 1]]), ExprMatrix([[3**n, 0], [0, 2**n]]))
    >>> matrix_power(ExprMatrix.from_rows([[1, 2], [3, 4]]), -2)
    ExprMatrix([[11/2, -5/2], [-15/4, 7/4]])
    >>> matrix_power(ExprMatrix.from_rows([[0, 1], [0, 0]]), n)
    ExprMatrix([[0**n, Piecewise((0, Eq(n, 0)), (0**(n - 1)*n, True))], [0, 0**n]])
    """
    digits = float_precision([M])
    if digits is not None:
        # exactly, for the rational numbers the floats store (see linalg)
        return _approximated(M, matrix_power(exact_matrix(M), n), digits)
    exponent = to_expr(n)
    size = _square(M)
    if isinstance(exponent, Integer):
        k = int(exponent)
        base = M if k >= 0 else inverse(M)
        result = ExprMatrix.eye(size)
        k = abs(k)
        while k:
            if k & 1:
                result = (result * base).applyfunc(normal)
            k >>= 1
            if k:
                base = (base * base).applyfunc(normal)
        return result
    symbol = _fresh_symbol(M)
    used = {s.name for s in exponent.free_symbols if isinstance(s, Symbol)}
    while symbol.name in used:
        symbol = Symbol(symbol.name + '_')

    def derivative(j: int, value: Expr) -> Expr:
        # the derivative of order j of x**n: n (n - 1) ... (n - j + 1) x**(n - j)
        falling: Expr = Integer(1)
        for i in range(j):
            falling = falling * (exponent - i)
        return falling * pow(value, exponent - j)

    generic = _with_parameter_cases(M, _spectral_sum(M, symbol, derivative), [exponent],
                                    lambda N: matrix_power(N, exponent))
    return _small_exponent_cases(M, generic, exponent)


def _small_exponent_cases(M: ExprMatrix, generic: ExprMatrix, exponent: Expr) -> ExprMatrix:
    """``generic``, the closed form of ``M**n`` for a symbol ``n``, with a
    case ``Eq(n, k)`` for each exponent ``0 <= k < size`` at which one of
    its entries is undefined. The eigenvalue zero with a Jordan block of
    size ``s`` contributes ``n (n - 1) ... (n - j + 1) 0**(n - j)`` for
    ``j < s``: ``0**(-1)*0`` at ``n = 0`` where ``M**0`` is the identity.
    Below the index of the eigenvalue zero (at most the size) the power is
    computed as a product."""
    if not isinstance(exponent, Symbol):
        return generic
    points: list[tuple[int, ExprMatrix, list[bool]]] = []
    for k in range(M.rows):
        at = generic.subs(exponent, Integer(k))
        undefined = [e.has(NaN, ComplexInfinity, Infinity, NegativeInfinity) for e in at.entries]
        if any(undefined):
            points.append((k, matrix_power(M, Integer(k)), undefined))
    if not points:
        return generic
    entries: list[Expr] = []
    for index, e in enumerate(generic.entries):
        pairs: list[PairLike] = [(value.entries[index], Eq(exponent, Integer(k)))
                                 for k, value, undefined in points if undefined[index]]
        entries.append(piecewise(*pairs, (e, True)) if pairs else e)
    return ExprMatrix(M.rows, M.cols, entries)
