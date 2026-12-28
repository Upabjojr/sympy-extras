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
``(x - a)**n*f`` at the root ``a``, computed in ``K[x]/(d)`` (SymPy
substitutes the derivatives of an undefined function), ``K`` the field of
the coefficients: ``QQ``, the rational functions ``QQ(a, b, ...)`` of the
parameters (the decomposition is generic in them, as SymPy's), or the
number field of the algebraic coefficients:

>>> apart(1/(x**3 + x + 1), x, full=True)
RootSum(_a**3 + _a + 1, Lambda(_a, (6*_a**2/31 - 9*_a/31 + 4/31)/(-_a + x)))
>>> apart(1/((x - 1)*(x + 2)), x, full=True)
-1/(3*(x + 2)) + 1/(3*(x - 1))
>>> apart(1/(x**2 + a), x, full=True)
-RootSum(_a**2 + a, Lambda(_a, _a/(-_a + x)))/(2*a)

Not ported yet: ``full=True`` with algebraic coefficients together with
parameters, algebraic coefficients together with parameters (``1/(x - I*a)``),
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
# in K[x]/(d) over QQ, QQ(a, ...) or a number field; the cases listed above not ported.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from math import factorial
from typing import Callable, Optional, TypeVar

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import Lambda, expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Float, Integer, Number, Rational, number_from_fraction
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy, Symbol

from .densearith import dup_add, dup_div, dup_mul, dup_pow, dup_quo, dup_rem, dup_sub
from .densebasic import dup_degree, dup_strip
from .densetools import dup_diff, dup_monic
from .domains.domain import Domain
from .domains.rationalfield import QQ
from .euclidtools import dup_gcd, dup_invert
from .sqfreetools import dup_sqf_list

from .polyerrors import CoercionFailed, PolynomialError
from .polytools import Extension, Poly, _common_gens, _extension_option, cancel, factor

__all__ = ['apart']

T = TypeVar('T')
U = TypeVar('U')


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


def _expr_of(f: list[T], x: Expr, K: Domain[T], to_expr: Callable[[T], Expr]) -> Expr:
    n = len(f) - 1
    return add(*[mul(to_expr(c), pow(x, Integer(n - i))) for i, c in enumerate(f) if not K.is_zero(c)])


def _taylor(f: list[T], k: int, d: list[T], K: Domain[T]) -> list[T]:
    """The ``k``-th Taylor coefficient ``f**(k)(x)/k!`` modulo ``d``."""
    derivative = dup_diff(f, k, K) if k else f
    scale = K.from_int(factorial(k))
    return dup_rem([K.quo(c, scale) for c in derivative], d, K)


# PORTED FROM SYMPY: sympy/polys/partfrac.py:apart_list_full_decomposition, assemble_partfrac_list
def full_decomposition(P: list[T], Q: list[T], x: Expr, K: Domain[T], to_expr: Callable[[T], Expr],
                       summand: Optional[Callable[[Expr, Expr, int], Expr]] = None) -> Expr:
    """Bronstein's full partial fraction decomposition of ``P/Q`` (``deg P
    < deg Q``, over the field ``K``, whose elements ``to_expr`` writes as
    expressions); with ``summand``, the sum over the roots ``a`` of
    ``summand(c, a, k)`` for each term ``c/(x - a)**k`` instead of the
    terms (the integrals of the terms, for a definite integral): for each square-free factor ``d**n`` of ``Q``
    and ``j = 0, ..., n - 1`` the sum over the roots ``a`` of ``d`` of
    ``c_j(a)/(x - a)**(n - j)``, ``c_j`` the ``j``-th Taylor coefficient of
    ``P/(R*u**n)`` at ``a`` (``Q = R*d**n``, ``u = d/(x - a)``, whose
    Taylor coefficients are those of ``d`` shifted by one), computed in
    ``K[x]/(d)``: ``d`` is square-free and coprime to ``R``, so that
    ``R*u**n`` is invertible at every root. The terms whose coefficient
    vanishes at a root drop out (``d`` divided by its gcd with ``c_j``,
    as in SymPy)."""
    from sympy_extras.polys.rootoftools import root_sum
    _, factors = dup_sqf_list(dup_monic(Q, K), K)
    result: Expr = Integer(0)
    for d, n in factors:
        if dup_degree(d) < 1:
            continue
        R = dup_quo(Q, dup_pow(d, n, K), K)
        # the series of u = d/(x - a) and of the denominator R*u**n at a, to order n, modulo d
        u = [_taylor(d, k + 1, d, K) for k in range(n)]
        power: list[list[T]] = [[K.one]] + [[] for _ in range(n - 1)]
        for _ in range(n):
            power = _series_product(power, u, d, K)
        S = _series_product([_taylor(R, k, d, K) for k in range(n)], power, d, K)
        inverse = dup_invert(S[0], d, K)
        coefficients: list[list[T]] = []
        for j in range(n):
            c = _taylor(P, j, d, K)
            for i in range(1, j + 1):
                c = dup_sub(c, dup_mul(S[i], coefficients[j - i], K), K)
            coefficients.append(dup_rem(dup_mul(c, inverse, K), d, K))
        for j, c in enumerate(coefficients):
            if not c:
                continue
            D = dup_monic(dup_quo(d, dup_gcd(c, d, K), K), K)
            if dup_degree(D) < 1:
                continue
            b = dup_rem(c, D, K)
            a = Dummy('a')
            coefficient = _expr_of(b, a, K, to_expr)
            fun = Lambda(a, summand(coefficient, a, n - j) if summand is not None else
                         mul(coefficient, pow(add(x, mul(Integer(-1), a)), Integer(-(n - j)))))
            result = add(result, root_sum(_expr_of(D, a, K, to_expr), fun, a, auto=False))
    return result


def _series_product(f: list[list[T]], g: list[list[T]], d: list[T], K: Domain[T]) -> list[list[T]]:
    """The product of two truncated series with coefficients in
    ``K[x]/(d)``, to the length of ``f``."""
    n = len(f)
    found: list[list[T]] = []
    for k in range(n):
        total: list[T] = []
        for i in range(k + 1):
            if i < len(f) and k - i < len(g):
                total = dup_add(total, dup_mul(f[i], g[k - i], K), K)
        found.append(dup_rem(total, d, K))
    return found


def _full_over(K: Domain[U], P: list[U], Q: list[U], x: Symbol, to_expr: Callable[[U], Expr]) -> Expr:
    """The full decomposition of ``P/Q`` over the field ``K``
    (``QQ(a, b, ...)`` or a number field), its elements written back by ``to_expr`` (generic in the
    parameters, as SymPy): the fraction reduced, its polynomial part split
    off."""
    if not Q:
        raise ZeroDivisionError('division by zero')
    h = dup_gcd(P, Q, K)
    P, Q = dup_quo(P, h, K), dup_quo(Q, h, K)
    polynomial, P = dup_div(P, Q, K)
    lead = Q[0]
    P = [K.quo(c, lead) for c in P]
    Q = dup_monic(Q, K)
    whole = _expr_of(polynomial, x, K, to_expr)
    if not P:
        return whole
    if dup_degree(Q) <= 1:
        return add(whole, mul(_expr_of(P, x, K, to_expr), pow(_expr_of(Q, x, K, to_expr), Integer(-1))))
    return add(whole, full_decomposition(P, Q, x, K, to_expr))


def _full_apart(numer: Expr, denom: Expr, x: Symbol) -> Expr:
    """The full decomposition of ``numer/denom`` whose coefficients have parameters or algebraic numbers: over
    ``QQ(a, b, ...)`` or the number field of the algebraic numbers.
    ``NotImplementedError`` when a coefficient is in neither (``pi``,
    ``exp(a)``, ``I*a``)."""
    from sympy_extras.integrals.trager import _algebraic, _algebraic_atoms, _NumberField, _parametric, _powers_of
    coefficients: list[Expr] = []
    for e in (numer, denom):
        try:
            coefficients.extend(_powers_of(e, x).values())
        except ValueError:
            raise NotImplementedError('%s is not a polynomial in %s' % (e, x)) from None
    parameters = sorted({s for c in coefficients for s in c.free_symbols if isinstance(s, Symbol)}, key=str)
    if not all(c.is_rational_function(*parameters) for c in coefficients if not _algebraic_atoms([c])):
        raise NotImplementedError('the coefficients of %s are not rational functions of the parameters' % (denom,))
    numbers = _algebraic_atoms(coefficients)
    try:
        if not numbers:
            L = _parametric(parameters)
            return _full_over(L.domain, L.from_expr(numer, x).rep, L.from_expr(denom, x).rep, x, L.expr)
        if parameters:
            # (over QQ(I)(a) the fractions are not reduced well: the decomposition of (x + I*a)/((x**2 +
            # a)*(x**3 + x + I)) had coefficients of hundreds of digits, and its gcds ran for minutes)
            found = _parametric_ext_apart(mul(numer, pow(denom, Integer(-1))), x, True)
            if found is not None:
                return found
            raise NotImplementedError('the full partial fraction decomposition with algebraic coefficients '
                                      'and parameters together is not ported yet')
        A = _algebraic(_NumberField(numbers))
        return _full_over(A.domain, A.from_expr(numer, x).rep, A.from_expr(denom, x).rep, x, A.expr)
    except (ArithmeticError, ValueError, CoercionFailed, PolynomialError) as error:
        raise NotImplementedError('the full partial fraction decomposition over the coefficients of %s: %s'
                                  % (denom, error)) from None


def _parametric_ext_apart(e: Expr, x: Symbol, full: bool = False) -> Optional[Expr]:
    """The decomposition of ``e`` whose coefficients have parameters and
    algebraic numbers together (``1/((x**2 + a)*(x - I))``, sympy-extras
    issue 77): the denominator factored over the number field in all the
    symbols, and the numerators from a linear system; generic in the
    parameters. With ``full`` the terms of a factor of degree two and more
    are sums over its roots. ``None`` when it does not apply."""
    from sympy_extras.integrals.trager import _powers_of
    from sympy_extras.matrices import ExprMatrix
    from sympy_extras.matrices.linalg import linear_solve
    from .numberfieldpolys import ext_factor_list_expr
    from .rootoftools import root_sum
    parameters = sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    if not parameters:
        return None
    numer, denom = e.as_numer_denom()
    try:
        lead, factors = ext_factor_list_expr(expand(denom), [x] + parameters, [])
        top = _powers_of(expand(numer), x)
        parts = [(g, k, max(_powers_of(g, x))) for g, k in factors if g.has(x)]
        for g, k in factors:
            if not g.has(x):
                lead = mul(lead, pow(g, Integer(k)))
        size = sum(k*d for _, k, d in parts)
        if size == 0:
            return None
        whole = mul(*[pow(g, Integer(k)) for g, k, _ in parts])
        # the unknowns: the quotient, and for each power of a factor a numerator of lower degree
        extra = max(max(top, default=0) - size + 1, 0)
        columns: list[Expr] = [mul(pow(x, Integer(i)), whole) for i in range(extra)]
        places: list[tuple[int, int, int]] = []
        for index, (g, k, d) in enumerate(parts):
            others = mul(*[pow(h, Integer(m)) for j, (h, m, _) in enumerate(parts) if j != index])
            for power in range(1, k + 1):
                for i in range(d):
                    columns.append(mul(pow(x, Integer(i)), others, pow(g, Integer(k - power))))
                    places.append((index, power, i))
        rows = size + extra
        zero: Expr = Integer(0)
        entries = [_powers_of(expand(c), x) for c in columns]
        A = ExprMatrix.from_rows([[c.get(i, zero) for c in entries] for i in range(rows)])
        solved = linear_solve(A, ExprMatrix.column([top.get(i, zero) for i in range(rows)]))
    except (CoercionFailed, PolynomialError, NotImplementedError, ValueError):
        return None
    if solved is None or not solved.is_unique:
        return None
    values = [solved.particular[i, 0] for i in range(len(columns))]
    result = add(*[mul(values[i], pow(x, Integer(i))) for i in range(extra)])
    numerators: dict[tuple[int, int], Expr] = {}
    for value, (index, power, i) in zip(values[extra:], places):
        numerators[index, power] = add(numerators.get((index, power), zero), mul(value, pow(x, Integer(i))))
    for (index, power), numerator in numerators.items():
        if numerator == zero:
            continue
        g, _, d = parts[index]
        if full and d > 1:
            if power > 1:
                return None
            a = Dummy('a')
            residue = mul(numerator, pow(g.diff(x), Integer(-1)))
            fun = Lambda(a, mul(to_expr(residue.subs(x, a)), pow(add(x, mul(Integer(-1), a)), Integer(-1))))
            term = root_sum(to_expr(g.subs(x, a)), fun, a, auto=False)
        else:
            term = mul(numerator, pow(g, Integer(-power)))
        result = add(result, term)
    return mul(pow(lead, Integer(-1)), result) if lead == Integer(1) or not isinstance(result, Add) else \
        add(*[mul(pow(lead, Integer(-1)), to_expr(t)) for t in result.args])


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
def _monic_denominators(term: Expr, x: Symbol) -> Expr:
    """``term`` with the bases of its denominator, polynomials in ``x``,
    made monic and their leading coefficients moved to the numerator: the
    rational numbers of floats have large denominators, which were left in
    the floats of the result (``-6.9e15*(x - 1)/(1.8e16*x**2 + 5.4e15)``)."""
    from sympy_extras.core.power import Pow
    numerator, denominator = term.as_numer_denom()
    if not denominator.has(x):
        return term
    scale: Expr = Integer(1)
    bases: list[Expr] = []
    for factor_ in Mul.make_args(denominator):
        base, exponent = (factor_.base, factor_.exp) if isinstance(factor_, Pow) else (factor_, Integer(1))
        if not base.has(x) or not isinstance(exponent, Integer) or not base.is_polynomial(x):
            scale = scale*factor_
            continue
        lc = Poly(base, x).LC()
        scale = scale*pow(lc, exponent)
        bases.append(pow(expand(base/lc), exponent))
    return mul(numerator/scale, *[pow(b, Integer(-1)) for b in bases])


@evaluating
def apart(f: ExprLike, x: Optional[ExprLike] = None, full: bool = False, extension: Extension = None,
          gaussian: bool = False) -> Expr:
    """The partial fraction decomposition of ``f`` in ``x`` (the only
    generator when ``x`` is not given); over the number field of
    ``extension`` and of the algebraic coefficients when there are some.

    A float is the rational number it stores (as the matrices and
    ``solve`` take it): the decomposition is the exact one of these
    rational numbers, its numbers written back as floats of the largest
    precision of the input. ``(0.5*x + 1)/(x**2 + 3.0*x + 2.0)`` is
    ``0.5/(x + 1.0)`` (sympy/sympy#11795, where SymPy raised or worked
    over a field of floats); a denominator which is irreducible over the
    rationals, as the one of floats rounded from real roots usually is,
    stays whole (the numerical factorisation over the reals is not done:
    docs/conventions.md, "Floats in apart").
    """
    e = to_expr(f)
    if not e.args:
        return e
    floats = [atom for atom in e.atoms(Float) if isinstance(atom, Float)]
    if floats:
        digits = max(atom.dps for atom in floats)
        rule: dict[Basic, Basic] = {atom: number_from_fraction(atom.as_fraction()) for atom in floats}
        exact = apart(e.xreplace(rule), x, full, extension, gaussian)
        variable = to_expr(x) if x is not None else None
        if isinstance(variable, Symbol):
            exact = add(*[_monic_denominators(term, variable) for term in Add.make_args(exact)])
        return exact.evalf(digits)
    if e.is_commutative is False:
        raise NotImplementedError('apart of noncommutative expressions is not ported yet')
    atoms = _extension_option(extension, gaussian)
    if atoms is not None and not full:
        found = _ext_apart(e, x, atoms)
        if found is not None:
            return found
    numer, denom = e.as_numer_denom()
    gens = (to_expr(x),) if x is not None else _common_gens(numer, denom)
    if full:
        variable = to_expr(x) if x is not None else None
        if variable is None:
            symbols = [s for s in e.free_symbols if isinstance(s, Symbol)]
            if len(symbols) != 1:
                raise NotImplementedError('the full partial fraction decomposition in several variables')
            variable = symbols[0]
        if not isinstance(variable, Symbol):
            raise NotImplementedError('the full partial fraction decomposition in %s' % (variable,))
        try:
            common, P, Q = Poly(numer, variable).cancel(Poly(denom, variable))
            if Q.is_ex:
                raise CoercionFailed('algebraic coefficients: over their number field')
        except (CoercionFailed, PolynomialError):
            return _full_apart(numer, denom, variable)
        polynomial, P = P.div(Q)
        dense_P, dense_Q = _dense_qq(P), _dense_qq(Q)
        if dense_P is None or dense_Q is None:
            return _full_apart(numer, denom, variable)
        if dup_degree(dense_Q) <= 1:
            return mul(common, add(polynomial.as_expr(), mul(P.as_expr(), pow(Q.as_expr(), Integer(-1)))))
        return mul(common, add(polynomial.as_expr(), full_decomposition(dense_P, dense_Q, variable, QQ, QQ.to_expr)))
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
        if Q.is_ex:
            # algebraic coefficients (sqrt(2)): over their number field
            raise CoercionFailed('the coefficients of %s are in EX' % (Q,))
    except CoercionFailed:
        found = _ext_apart(e, x, [])
        if found is None and isinstance(gens[0], Symbol):
            found = _parametric_ext_apart(e, gens[0])
        if found is None:
            raise
        return found
    polynomial, P = P.div(Q)
    if Q.degree() <= 1:
        partial = mul(P.as_expr(), pow(Q.as_expr(), Integer(-1)))
    else:
        partial = _undetermined_coefficients(P, Q)
    terms = add(*[factor(t) for t in (partial.args if isinstance(partial, Add) else (partial,))])
    return mul(common, add(polynomial.as_expr(), terms))
