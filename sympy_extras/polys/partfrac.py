"""``apart``: the partial fraction decomposition of a rational function
in one variable (the coefficients may depend on other symbols).

Ported from SymPy's ``sympy.polys.partfrac`` (``apart`` and
``apart_undetermined_coeffs``): numerator and denominator cancelled
(``Poly.cancel``), the polynomial part split off by division, the
denominator factored over ``QQ`` (or ``ZZ[a]``), and for each factor
``f**k`` the numerators of ``1/f, ..., 1/f**k`` taken with undetermined
coefficients, found by Gauss-Jordan elimination over the rational
functions of the parameters (SymPy calls ``solve``); every term is then
factored.

>>> from sympy_extras.core import Symbol
>>> x, a = Symbol('x'), Symbol('a')
>>> apart(1/((x - 1)*(x + 2)), x), apart((x**3 + 1)/(x**2 - 1), x)
(-1/(3*(x + 2)) + 1/(3*(x - 1)), x + 1/(x - 1))
>>> apart(1/((x - a)*(x + 1)), x)
-1/((a + 1)*(x + 1)) + 1/((-a + x)*(a + 1))

Coefficients which are algebraic numbers (``I``, ``sqrt(2)``), and the
option ``extension`` (``True`` or the algebraic numbers to adjoin;
``gaussian=True`` adjoins ``I``), take the decomposition over the number
field they generate, the denominator split into its irreducible factors
over it (:func:`~sympy_extras.polys.numberfieldpolys.ext_apart`):

>>> from sympy_extras.core import I, sqrt
>>> apart(1/(x**2 + 1), x, extension=I), apart(1/(x**2 - 2), x, extension=sqrt(2))
(I/(2*(x + I)) - I/(2*(x - I)), -sqrt(2)/(4*(x + sqrt(2))) + sqrt(2)/(4*(x - sqrt(2))))

With ``full=True`` the denominator is not factored: Bronstein's full
partial fraction decomposition [1]_ (SymPy's ``apart_full_decomposition``)
writes the terms of each square-free factor ``d**n`` of the denominator as
sums over the roots of ``d`` (:class:`~sympy_extras.polys.rootoftools.RootSum`,
the sums over linear factors written with their roots; ``doit`` writes the
others with the roots when ``roots`` finds them all). The coefficient of
``1/(x - a)**(n - j)`` is the ``j``-th Taylor coefficient of
``(x - a)**n*f`` at the root ``a``, computed in ``QQ[x]/(d)`` (SymPy
substitutes the derivatives of an undefined function); coefficients in
``QQ`` only:

>>> apart(1/(x**3 + x + 1), x, full=True)
RootSum(_a**3 + _a + 1, Lambda(_a, (6*_a**2/31 - 9*_a/31 + 4/31)/(-_a + x)))
>>> apart(1/((x - 1)*(x + 2)), x, full=True)
-1/(3*(x + 2)) + 1/(3*(x - 1))

Not ported yet: ``full=True`` with parameters or algebraic coefficients,
algebraic coefficients together with parameters (``1/(x - I*a)``),
divisors whose leading coefficient depends on the parameters (SymPy's
fraction field ``ZZ(a)``), noncommutative factors.

References
==========

.. [1] M. Bronstein, B. Salvy, Full partial fraction decomposition of
       rational functions, Proceedings ISSAC '93, ACM Press, 1993,
       pp. 157-160.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/partfrac.py (apart, apart_undetermined_coeffs,
# apart_full_decomposition, apart_list_full_decomposition, assemble_partfrac_list) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the linear system solved by Gauss-Jordan elimination
# with cancel instead of solve; algebraic coefficients through
# numberfieldpolys.ext_apart; the full decomposition by Taylor coefficients
# in QQ[x]/(d); the cases listed above not ported.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from math import factorial
from typing import Optional

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import Lambda
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Number, Rational, number_from_fraction
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy

from .densearith import dup_add, dup_mul, dup_quo, dup_rem, dup_sub
from .densebasic import dup_degree, dup_strip
from .densetools import dup_diff, dup_monic
from .domains.rationalfield import QQ
from .euclidtools import dup_gcd, dup_invert
from .sqfreetools import dup_sqf_list

from .polyerrors import CoercionFailed, PolynomialError
from .polytools import Extension, Poly, _common_gens, _extension_option, cancel, factor

__all__ = ['apart']


def _solve_linear(matrix: list[list[Expr]], rhs: list[Expr]) -> list[Expr]:
    """The unique solution of a square linear system with entries rational
    functions (Gauss-Jordan elimination, every entry cancelled)."""
    n = len(rhs)
    rows = [[cancel(v) for v in row] + [cancel(r)] for row, r in zip(matrix, rhs)]
    for col in range(n):
        pivot = next((i for i in range(col, n) if not _is_zero(rows[i][col])), None)
        if pivot is None:
            raise ValueError('singular system in the partial fraction decomposition')
        rows[col], rows[pivot] = rows[pivot], rows[col]
        inverse = pow(rows[col][col], Integer(-1))
        rows[col] = [cancel(mul(v, inverse)) for v in rows[col]]
        for i in range(n):
            if i != col and not _is_zero(rows[i][col]):
                factor_i = rows[i][col]
                rows[i] = [cancel(add(v, mul(Integer(-1), factor_i, w))) for v, w in zip(rows[i], rows[col])]
    return [row[n] for row in rows]


def _is_zero(e: Expr) -> bool:
    return isinstance(e, Number) and e == 0


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_undetermined_coeffs
def _undetermined_coefficients(P: Poly, Q: Poly) -> Expr:
    x = Q.gen
    _, factors = Q.factor_list()
    blocks: list[tuple[int, Poly, Poly, int]] = []
    for f, k in factors:
        n, q = f.degree(), Q
        for i in range(1, k + 1):
            q = q.exquo(f)
            blocks.append((n, q, f, i))
    size = sum(n for n, _, _, _ in blocks)
    columns: list[list[Expr]] = []
    for n, q, _, _ in blocks:
        for j in range(n):
            shifted = q * Poly(pow(x, Integer(n - 1 - j)), x)
            columns.append([shifted.nth(k) for k in range(size)])
    matrix = [[columns[c][r] for c in range(len(columns))] for r in range(size)]
    rhs = [P.nth(k) for k in range(size)]
    solution = _solve_linear(matrix, rhs)
    result: Expr = Integer(0)
    position = 0
    for n, _, f, i in blocks:
        h = add(*[mul(solution[position + j], pow(x, Integer(n - 1 - j))) for j in range(n)])
        position += n
        result = add(result, mul(h, pow(pow(f.as_expr(), Integer(i)), Integer(-1))))
    return result


def _dense_qq(p: Poly) -> Optional[list[Fraction]]:
    """The coefficients of a univariate polynomial over ``QQ``, highest
    degree first; ``None`` for others."""
    found: list[Fraction] = []
    for c in p.all_coeffs():
        if not isinstance(c, Rational):
            return None
        found.append(c.as_fraction())
    return dup_strip(found, QQ)


def _expr_of(f: list[Fraction], x: Expr) -> Expr:
    n = len(f) - 1
    return add(*[mul(number_from_fraction(c), pow(x, Integer(n - i))) for i, c in enumerate(f) if c])


def _taylor(f: list[Fraction], k: int, d: list[Fraction]) -> list[Fraction]:
    """The ``k``-th Taylor coefficient ``f**(k)(x)/k!`` modulo ``d``."""
    derivative = dup_diff(f, k, QQ) if k else f
    scale = Fraction(1, factorial(k))
    return dup_rem([c*scale for c in derivative], d, QQ)


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_list_full_decomposition, assemble_partfrac_list
def _full_decomposition(P: list[Fraction], Q: list[Fraction], x: Expr) -> Expr:
    """Bronstein's full partial fraction decomposition of ``P/Q`` (``deg P
    < deg Q``, over ``QQ``): for each square-free factor ``d**n`` of ``Q``
    and ``j = 0, ..., n - 1`` the sum over the roots ``a`` of ``d`` of
    ``c_j(a)/(x - a)**(n - j)``, ``c_j`` the ``j``-th Taylor coefficient of
    ``P/(R*u**n)`` at ``a`` (``Q = R*d**n``, ``u = d/(x - a)``, whose
    Taylor coefficients are those of ``d`` shifted by one), computed in
    ``QQ[x]/(d)``: ``d`` is square-free and coprime to ``R``, so that
    ``R*u**n`` is invertible at every root. The terms whose coefficient
    vanishes at a root drop out (``d`` divided by its gcd with ``c_j``,
    as in SymPy)."""
    from sympy_extras.polys.rootoftools import root_sum
    _, factors = dup_sqf_list(dup_monic(Q, QQ), QQ)
    result: Expr = Integer(0)
    for d, n in factors:
        if dup_degree(d) < 1:
            continue
        R = dup_quo(Q, _power(d, n), QQ)
        # the series of u = d/(x - a) and of the denominator R*u**n at a, to order n, modulo d
        u = [_taylor(d, k + 1, d) for k in range(n)]
        power: list[list[Fraction]] = [[Fraction(1)]] + [[] for _ in range(n - 1)]
        for _ in range(n):
            power = _series_product(power, u, d)
        S = _series_product([_taylor(R, k, d) for k in range(n)], power, d)
        inverse = dup_invert(S[0], d, QQ)
        coefficients: list[list[Fraction]] = []
        for j in range(n):
            c = _taylor(P, j, d)
            for i in range(1, j + 1):
                c = dup_sub(c, dup_mul(S[i], coefficients[j - i], QQ), QQ)
            coefficients.append(dup_rem(dup_mul(c, inverse, QQ), d, QQ))
        for j, c in enumerate(coefficients):
            if not c:
                continue
            D = dup_quo(d, dup_gcd(c, d, QQ), QQ)
            if dup_degree(D) < 1:
                continue
            b = dup_rem(c, D, QQ)
            a = Dummy('a')
            fun = Lambda(a, mul(_expr_of(b, a), pow(add(x, mul(Integer(-1), a)), Integer(-(n - j)))))
            result = add(result, root_sum(_expr_of(D, a), fun, a, auto=False))
    return result


def _power(f: list[Fraction], n: int) -> list[Fraction]:
    result = [Fraction(1)]
    for _ in range(n):
        result = dup_mul(result, f, QQ)
    return result


def _series_product(f: list[list[Fraction]], g: list[list[Fraction]], d: list[Fraction]) -> list[list[Fraction]]:
    """The product of two truncated series with coefficients in
    ``QQ[x]/(d)``, to the length of ``f``."""
    n = len(f)
    found: list[list[Fraction]] = []
    for k in range(n):
        total: list[Fraction] = []
        for i in range(k + 1):
            if i < len(f) and k - i < len(g):
                total = dup_add(total, dup_mul(f[i], g[k - i], QQ), QQ)
        found.append(dup_rem(total, d, QQ))
    return found


def _ext_apart(e: Expr, x: Optional[ExprLike], atoms: list[Expr]) -> Optional[Expr]:
    """The decomposition over the number field of ``atoms`` and of the
    algebraic coefficients
    (:func:`~sympy_extras.polys.numberfieldpolys.ext_apart`); ``None`` when
    there is no algebraic number, a coefficient is not one, or ``x`` is
    not given and ``e`` has several symbols."""
    from .numberfieldpolys import ext_apart
    if x is not None:
        variable = to_expr(x)
    else:
        symbols = sorted(e.free_symbols, key=str)
        if len(symbols) != 1:
            return None
        variable = symbols[0]
    try:
        return ext_apart(e, variable, atoms)
    except (CoercionFailed, PolynomialError):
        return None


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart
def apart(f: ExprLike, x: Optional[ExprLike] = None, full: bool = False, extension: Extension = None,
          gaussian: bool = False) -> Expr:
    """The partial fraction decomposition of ``f`` in ``x`` (the only
    generator when ``x`` is not given); over the number field of
    ``extension`` and of the algebraic coefficients when there are some."""
    e = to_expr(f)
    if not e.args:
        return e
    if e.is_commutative is False:
        raise NotImplementedError('apart of noncommutative expressions is not ported yet')
    atoms = _extension_option(extension, gaussian)
    if atoms is not None and not full:
        found = _ext_apart(e, x, atoms)
        if found is not None:
            return found
    numer, denom = e.as_numer_denom()
    gens = (to_expr(x),) if x is not None else _common_gens(numer, denom)
    if full and (len(gens) != 1 or gens[0].is_number):
        raise NotImplementedError('the full partial fraction decomposition with parameters or algebraic '
                                  'coefficients is not ported yet')
    if x is None and any(g.is_number for g in gens):
        found = _ext_apart(e, x, [])
        if found is None:
            raise CoercionFailed('algebraic coefficients with parameters are not ported yet')
        return found
    if len(gens) > 1:
        cancelled = cancel(e)
        if cancelled != e:
            return apart(cancelled, x, full)
        raise NotImplementedError('multivariate partial fraction decomposition')
    try:
        common, P, Q = Poly(numer, *gens).cancel(Poly(denom, *gens))
    except CoercionFailed:
        found = _ext_apart(e, x, [])
        if found is None:
            raise
        return found
    polynomial, P = P.div(Q)
    if Q.degree() <= 1:
        partial = mul(P.as_expr(), pow(Q.as_expr(), Integer(-1)))
    elif full:
        dense_P, dense_Q = _dense_qq(P), _dense_qq(Q)
        if dense_P is None or dense_Q is None:
            raise NotImplementedError('the full partial fraction decomposition with parameters or algebraic '
                                      'coefficients is not ported yet')
        return mul(common, add(polynomial.as_expr(), _full_decomposition(dense_P, dense_Q, Q.gen)))
    else:
        partial = _undetermined_coefficients(P, Q)
    terms = add(*[factor(t) for t in (partial.args if isinstance(partial, Add) else (partial,))])
    return mul(common, add(polynomial.as_expr(), terms))
