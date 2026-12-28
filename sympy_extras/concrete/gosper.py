"""Gosper's algorithm for the indefinite summation of hypergeometric terms
(SymPy's ``gosper_normal``, ``gosper_term``, ``gosper_sum``), with
``hypersimp``.

Ported from SymPy's ``sympy.concrete.gosper``. SymPy works with
polynomials over a field of the parameters; here a polynomial in ``n`` is
the list of its coefficients, expressions kept cancelled (the elements of
that field), with the resultant from the typed polynomials (or the
Sylvester determinant) and its nonnegative integer roots from its linear
factors.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.functions import binomial, factorial
>>> from sympy_extras.concrete.gosper import gosper_sum, gosper_term
>>> i, m, n = Symbol('i', integer=True), Symbol('m', integer=True), Symbol('n', integer=True)
>>> gosper_sum(i*factorial(i), (i, 0, n)), gosper_term(1/(i*(i + 1)), i)
(n*factorial(n) + factorial(n) - 1, -i - 1)
>>> gosper_sum(binomial(m, i)*(-1)**i, (i, 0, n))
(-1)**n*(m - n)*binomial(m, n)/m
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/concrete/gosper.py (gosper_normal, gosper_term,
# gosper_sum), sympy/simplify/simplify.py (hypersimp) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the polynomials are coefficient lists over the cancelled
# expressions; the linear system of the coefficients is solved by
# elimination.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol

__all__ = ['hypersimp', 'consecutive_ratio', 'gosper_normal', 'gosper_term', 'gosper_sum', 'gosper_definite']

ZERO = Integer(0)
ONE = Integer(1)


def _c(e: Expr) -> Expr:
    from sympy_extras.polys.polytools import cancel
    return cancel(e)


class _UPoly:
    """A polynomial in ``n``: the coefficients, the constant first, each
    cancelled (an element of the field of the parameters)."""

    __slots__ = ('c',)

    def __init__(self, coeffs: Sequence[Expr]) -> None:
        cs = [_c(e) for e in coeffs]
        while cs and cs[-1] == 0:
            cs.pop()
        self.c: list[Expr] = cs

    @classmethod
    def of(cls, e: Expr, n: Symbol) -> _UPoly:
        """``e``, a polynomial in ``n`` (``ValueError`` otherwise)."""
        from sympy_extras.core.add import Add
        from sympy_extras.core.function import expand
        by: dict[int, list[Expr]] = {}
        ex = expand(e)
        for t in (ex.args if isinstance(ex, Add) else (ex,)):
            assert isinstance(t, Expr)
            coeff, k = t.as_coeff_exponent(n)
            if coeff.has(n) or not isinstance(k, Integer) or k.p < 0:
                raise ValueError('%s is not a polynomial in %s' % (e, n))
            by.setdefault(k.p, []).append(coeff)
        from sympy_extras.core.add import add
        top = max(by) if by else 0
        return cls([add(*by.get(k, [])) for k in range(top + 1)])

    def is_zero(self) -> bool:
        return not self.c

    def degree(self) -> int:
        return len(self.c) - 1

    def lc(self) -> Expr:
        return self.c[-1] if self.c else ZERO

    def nth(self, k: int) -> Expr:
        return self.c[k] if 0 <= k < len(self.c) else ZERO

    def as_expr(self, n: Expr) -> Expr:
        from sympy_extras.core.add import add
        return add(*[c * n**k for k, c in enumerate(self.c)])

    def __add__(self, other: _UPoly) -> _UPoly:
        size = max(len(self.c), len(other.c))
        return _UPoly([self.nth(k) + other.nth(k) for k in range(size)])

    def __sub__(self, other: _UPoly) -> _UPoly:
        size = max(len(self.c), len(other.c))
        return _UPoly([self.nth(k) - other.nth(k) for k in range(size)])

    def __mul__(self, other: _UPoly) -> _UPoly:
        if self.is_zero() or other.is_zero():
            return _UPoly([])
        out: list[Expr] = [ZERO] * (len(self.c) + len(other.c) - 1)
        for i, a in enumerate(self.c):
            for j, b in enumerate(other.c):
                out[i + j] = out[i + j] + a * b
        return _UPoly(out)

    def diff(self) -> _UPoly:
        """The derivative."""
        return _UPoly([c * k for k, c in enumerate(self.c)][1:])

    def scale(self, k: Expr) -> _UPoly:
        return _UPoly([c * k for c in self.c])

    def monic(self) -> _UPoly:
        return self.scale(1 / self.lc()) if self.c else self

    def divmod(self, other: _UPoly) -> tuple[_UPoly, _UPoly]:
        rem = list(self.c)
        q: list[Expr] = [ZERO] * max(len(rem) - len(other.c) + 1, 1)
        lc = other.lc()
        while len(rem) >= len(other.c) and rem:
            k = len(rem) - len(other.c)
            factor = _c(rem[-1] / lc)
            q[k] = factor
            for j, b in enumerate(other.c):
                rem[j + k] = _c(rem[j + k] - factor * b)
            while rem and rem[-1] == 0:
                rem.pop()
        return _UPoly(q), _UPoly(rem)

    def quo(self, other: _UPoly) -> _UPoly:
        return self.divmod(other)[0]

    def gcd(self, other: _UPoly) -> _UPoly:
        """The monic gcd (SymPy's gcd over a field)."""
        a, b = self, other
        while not b.is_zero():
            a, b = b, a.divmod(b)[1]
        return a.monic() if not a.is_zero() else _UPoly([ONE])

    def shift(self, s: Expr) -> _UPoly:
        """``p(n + s)``."""
        from sympy_extras.functions.combinatorial.factorials import binomial
        out: list[Expr] = [ZERO] * len(self.c)
        for k, c in enumerate(self.c):
            for j in range(k + 1):
                out[j] = out[j] + c * binomial(Integer(k), Integer(j)) * s**(k - j)
        return _UPoly(out)


def _determinant(rows: list[list[Expr]]) -> Expr:
    """The determinant by fraction-free (Bareiss) elimination."""
    m = [list(r) for r in rows]
    size = len(m)
    if size == 0:
        return ONE
    sign = 1
    previous: Expr = ONE
    for k in range(size - 1):
        if m[k][k] == 0:
            pivot = next((r for r in range(k + 1, size) if m[r][k] != 0), None)
            if pivot is None:
                return ZERO
            m[k], m[pivot] = m[pivot], m[k]
            sign = -sign
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                m[i][j] = _c((m[i][j] * m[k][k] - m[i][k] * m[k][j]) / previous)
        previous = m[k][k]
    return _c(sign * m[size - 1][size - 1])


def _resultant(a: _UPoly, b: _UPoly) -> Expr:
    """The resultant of ``a`` and ``b`` up to a factor free of the
    symbols of ``b`` which are not in ``a`` (only its roots in them are
    used): of the polynomials with the denominators of their coefficients
    cleared, by the typed polynomials; by the Sylvester determinant when
    a coefficient is outside their domains."""
    da, db = a.degree(), b.degree()
    if da < 0 or db < 0:
        return ZERO
    size = da + db
    if size == 0:
        return ONE
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import resultant
    x = Dummy('x')
    try:
        cleared = [_cleared(p, x) for p in (a, b)]
        return resultant(cleared[0], cleared[1], x)
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        pass
    rows: list[list[Expr]] = []
    for k in range(db):
        row: list[Expr] = [ZERO] * size
        for j, c in enumerate(reversed(a.c)):
            row[k + j] = c
        rows.append(row)
    for k in range(da):
        row = [ZERO] * size
        for j, c in enumerate(reversed(b.c)):
            row[k + j] = c
        rows.append(row)
    return _determinant(rows)


def _cleared(p: _UPoly, x: Symbol) -> Expr:
    """``p`` in ``x`` times the lcm of the denominators of its
    coefficients."""
    from sympy_extras.core.add import add
    from sympy_extras.polys.polytools import lcm_list
    scale = lcm_list([c.as_numer_denom()[1] for c in p.c])
    return add(*[_c(c * scale) * x**k for k, c in enumerate(p.c)])


def _nonnegative_integer_roots(r: Expr, h: Symbol) -> list[int]:
    """The nonnegative integer roots of ``r`` in ``h`` (SymPy's integer
    ``ground_roots``), from the linear factors of its factorization."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.polys.polytools import factor
    from sympy_extras.polys.rationaltools import together
    numer, _ = together(r).as_numer_denom()
    roots: set[int] = set()
    f = factor(numer)
    for t in (f.args if isinstance(f, Mul) else (f,)):
        assert isinstance(t, Expr)
        base = t.args[0] if isinstance(t, Pow) else t
        assert isinstance(base, Expr)
        if not base.has(h):
            continue
        try:
            p = _UPoly.of(base, h)
        except ValueError:
            continue
        if p.degree() == 1:
            root = _c(-p.nth(0) / p.nth(1))
            if isinstance(root, Integer) and root.p >= 0:
                roots.add(root.p)
    return sorted(roots)


def _dispersion_set(A: _UPoly, B: _UPoly, n: Symbol) -> Optional[list[int]]:
    """The nonnegative integers ``h`` with ``gcd(A(n), B(n + h)) != 1``
    (the nonnegative integer roots of the resultant of ``A(n)`` and ``B(n
    + h)``), from the irreducible factors of ``A`` and ``B``: ``r(n + h)``
    is ``p(n)`` for monic factors ``p`` of ``A`` and ``r`` of ``B`` of one
    degree ``d``, which gives ``h`` from the coefficients of ``n**(d - 1)``;
    ``None`` when they cannot be factored. The resultant of two
    polynomials of degree 3 with four parameters took a minute (known bugs,
    batch 30: the symbolic Pfaff-Saalschütz sum spent most of its time
    there).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.concrete.gosper import _UPoly, _dispersion_set
    >>> n, a = symbols('n a')
    >>> _dispersion_set(_UPoly.of((n + a)*(n + 3), n), _UPoly.of((n + a - 2)*(n - 1), n), n)
    [2, 4]
    """
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import factor_list
    try:
        parts = [[f for f, _ in factor_list(_cleared(p, n))[1] if f.has(n)] for p in (A, B)]
        factors = [[_UPoly.of(f, n).monic() for f in fs] for fs in parts]
    except (BasePolynomialError, ValueError, TypeError, NotImplementedError):
        return None
    found: set[int] = set()
    for p in factors[0]:
        d = p.degree()
        for r in factors[1]:
            if r.degree() != d or d < 1:
                continue
            h = _c((p.nth(d - 1) - r.nth(d - 1))/d)
            if not isinstance(h, Integer) or h.p < 0 or h.p in found:
                continue
            if all(_c(u - v) == ZERO for u, v in zip(r.shift(h).c, p.c)):
                found.add(h.p)
    return sorted(found)


# PORTED FROM SYMPY: sympy/concrete/gosper.py:gosper_normal
def gosper_normal(f: Expr, g: Expr, n: Symbol) -> tuple[_UPoly, _UPoly, _UPoly]:
    """The Gosper normal form ``f/g = Z*A*C(n + 1)/(B*C(n))`` of two
    polynomials: ``(Z*A, B, C)``, ``gcd(A(n), B(n + h)) = 1`` for every
    nonnegative integer ``h``."""
    p, q = _UPoly.of(f, n), _UPoly.of(g, n)
    a, A = p.lc(), p.monic()
    b, B = q.lc(), q.monic()
    C = _UPoly([ONE])
    Z = _c(a / b)
    dispersion = _dispersion_set(A, B, n)
    if dispersion is None:
        h = Dummy('h')
        dispersion = _nonnegative_integer_roots(_resultant(A, B.shift(h)), h)
    for i in dispersion:
        d = A.gcd(B.shift(Integer(i)))
        A = A.quo(d)
        B = B.quo(d.shift(Integer(-i)))
        for j in range(1, i + 1):
            C = C * d.shift(Integer(-j))
    return A.scale(Z), B, C


# PORTED FROM SYMPY: sympy/simplify/simplify.py:hypersimp
def hypersimp(f: ExprLike, k: Symbol) -> Optional[Expr]:
    """The ratio ``f(k + 1)/f(k)`` simplified when it is a rational function
    of ``k`` (``f`` a hypergeometric term), ``None`` otherwise."""
    from sympy_extras.simplify.simplify import simplify
    g = consecutive_ratio(f, k)
    if g is None:
        return None
    return simplify(g, ratio=float('inf'))


# PORTED FROM SYMPY: sympy/simplify/simplify.py:hypersimp (its steps
# before the final simplify)
def consecutive_ratio(f: ExprLike, k: Symbol) -> Optional[Expr]:
    """The ratio ``f(k + 1)/f(k)`` with the functions rewritten in gamma,
    expanded and the powers combined, when it is a rational function of
    ``k``; ``None`` otherwise (:func:`hypersimp` without its final
    simplification).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import factorial, sin
    >>> k = Symbol('k')
    >>> consecutive_ratio(factorial(k)*2**k, k), consecutive_ratio(sin(k), k)
    (2*k + 2, None)
    """
    from sympy_extras.core.function import expand_func
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_fold
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.simplify.powsimp import powsimp
    e = to_expr(f)
    if e.has(Piecewise):
        return _piecewise_ratio(e, k)
    shifted = e.subs(k, k + 1)
    assert isinstance(shifted, Expr)
    g = shifted / e
    rewritten = g.rewrite(Gamma)
    assert isinstance(rewritten, Expr)
    g = rewritten
    branches = [g]
    if g.has(Piecewise):
        # (the cases of rewritten factorials: the last one is the generic one; the first one too, each case being
        # an identity for the integers k. In the last one the signs (-1)**k of the rising factorials and a power
        # 2**(-k - 1) were (-2)**(-k - 1), which powsimp does not combine with 2**k: the ratio of
        # RisingFactorial(a, k)*RisingFactorial(b, k)/(RisingFactorial(c, k)*factorial(k)*2**k) was no rational
        # function and the sum of the term, Gauss's second theorem, was left alone; SymPy's hypersimp has the same)
        folded = piecewise_fold(g)
        assert isinstance(folded, Piecewise)
        branches = [folded.args[-1].expr, folded.args[0].expr]
    for g in branches:
        g = expand_func(g)
        g = powsimp(g, deep=True, combine='exp')
        if g.is_rational_function(k):
            return g
    return None


def _piecewise_ratio(e: Expr, k: Symbol) -> Optional[Expr]:
    """The consecutive ratio of a term with cases: the ratio of the pieces
    when it is the same in all of them and no condition depends on ``k``,
    ``None`` otherwise. SymPy takes the last piece: the ratio of
    ``Piecewise((2**k, k < 5), (3**k, True))`` was 3, and the sum from 0
    to ``n`` by Gosper's algorithm ``23/2`` at ``n = 3``, where it is 15."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_fold
    from sympy_extras.simplify.simplify import simplify
    folded = piecewise_fold(e)
    if not isinstance(folded, Piecewise):
        return None if folded.has(Piecewise) else consecutive_ratio(folded, k)
    first: Optional[Expr] = None
    for pair in folded.args:
        if pair.cond.has(k) or pair.expr.has(Piecewise):
            return None
        ratio = consecutive_ratio(pair.expr, k)
        if ratio is None or (first is not None and simplify(ratio - first) != 0):
            return None
        first = ratio if first is None else first
    return first


def _solve_linear(equations: list[Expr], unknowns: list[Dummy]) -> Optional[dict[Symbol, Expr]]:
    """SymPy's ``solve`` of a linear system: a solution of the consistent
    system (free unknowns left out), ``None`` when inconsistent."""
    rows: list[list[Expr]] = []
    for eq in equations:
        row = [_c(eq.diff(u)) for u in unknowns]
        constant = eq
        for u in unknowns:
            subbed = constant.subs(u, ZERO)
            assert isinstance(subbed, Expr)
            constant = subbed
        rows.append(row + [_c(-constant)])
    pivots: list[int] = []
    r = 0
    width = len(unknowns)
    for col in range(width):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        lead = rows[r][col]
        rows[r] = [_c(v / lead) for v in rows[r]]
        for i in range(len(rows)):
            if i != r and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [_c(v - factor * w) for v, w in zip(rows[i], rows[r])]
        pivots.append(col)
        r += 1
    for row in rows[r:]:
        if row[-1] != 0:
            return None
    solution: dict[Symbol, Expr] = {}
    for i, col in enumerate(pivots):
        rest = rows[i][-1]
        for j in range(width):
            if j != col and j not in pivots and rows[i][j] != 0:
                rest = rest - rows[i][j] * unknowns[j]
        solution[unknowns[col]] = _c(rest)
    return solution


# PORTED FROM SYMPY: sympy/concrete/gosper.py:gosper_term
def gosper_term(f: ExprLike, n: Symbol) -> Optional[Expr]:
    """The rational function ``g`` for which ``g*f`` is an antidifference
    of ``f`` (``g(n + 1)*f(n + 1) - g(n)*f(n) = f(n)``); ``None`` when ``f``
    is not Gosper-summable."""
    r = hypersimp(f, n)
    if r is None:
        return None
    p, q = r.as_numer_denom()
    A, B, C = gosper_normal(p, q, n)
    B = B.shift(Integer(-1))
    N, M, K = A.degree(), B.degree(), C.degree()
    D: set[Expr]
    if N != M or A.lc() != B.lc():
        D = {Integer(K - max(N, M))}
    elif not N:
        D = {Integer(K - N + 1), ZERO}
    else:
        D = {Integer(K - N + 1), _c((B.nth(N - 1) - A.nth(N - 1)) / A.lc())}
    candidates = [d.p for d in D if isinstance(d, Integer) and d.p >= 0]
    if not candidates:
        return None
    d = max(candidates)
    coeffs = [Dummy('c%d' % k) for k in range(d + 1)]
    # SymPy's Poly(coeffs, n): the leading coefficient first
    x = _UPoly(list(reversed(coeffs)))
    H = A * x.shift(ONE) - B * x - C
    solution = _solve_linear(H.c, coeffs)
    if solution is None:
        return None
    xe = x.as_expr(n)
    subbed = xe.subs(solution)
    assert isinstance(subbed, Expr)
    xe = subbed
    for coeff in coeffs:
        if coeff not in solution:
            zeroed = xe.subs(coeff, ZERO)
            assert isinstance(zeroed, Expr)
            xe = zeroed
    if xe.is_zero is True or xe == 0:
        return None
    return B.as_expr(n) * xe / C.as_expr(n)


# PORTED FROM SYMPY: sympy/concrete/gosper.py:gosper_sum
@evaluating
def gosper_sum(f: ExprLike, k: Union[Symbol, tuple[Symbol, Expr, Expr]]) -> Optional[Expr]:
    """The sum of the hypergeometric term ``f`` by Gosper's algorithm:
    indefinite for a symbol, definite over ``(k, a, b)``; ``None`` when
    ``f`` is not Gosper-summable."""
    from sympy_extras.polys.polytools import factor
    e = to_expr(f)
    if isinstance(k, Symbol):
        g = gosper_term(e, k)
        if g is None:
            return None
        return factor(e * g)
    var, a, b = k
    g = gosper_term(e, var)
    if g is None:
        return None
    # (the limits as expressions: the doctests give integers)
    return gosper_definite(e, g, (var, to_expr(a), to_expr(b)))


def difference_at_bounds(upper: Expr, lower: Expr, limits: tuple[Symbol, Expr, Expr]) -> Optional[Expr]:
    """``upper`` at the bound ``b`` minus ``lower`` at the bound ``a`` of
    ``limits = (var, a, b)``, by substitution, at an infinite bound by a
    limit where the substitution leaves an infinity or ``nan``. ``None``
    when such a limit is not found, or for two infinities which do not
    add up. (The substitution of ``oo`` alone left ``2 - oo*beta(oo,
    3/2)`` for the divergent sum of ``k*beta(k, 3/2)``, the mean of a
    Yule-Simon distribution, sympy/sympy#31294 D1, and ``nan`` for the
    sum of ``k**2/2**k``.)"""
    var, a, b = limits
    values: list[Expr] = []
    at_infinity = False
    for expr, point in ((upper, b), (lower, a)):
        value = as_expr(expr.subs(var, point))
        if isinstance(point, (Infinity, NegativeInfinity)):
            at_infinity = True
            if value.has(NaN, Infinity, NegativeInfinity, ComplexInfinity, AccumBounds):
                found = _limit_at(expr, var, point)
                if found is None:
                    return None
                value = found
        values.append(value)
    result = values[0] - values[1]
    return None if at_infinity and result.has(NaN) else result


def _limit_at(e: Expr, var: Symbol, point: Expr) -> Optional[Expr]:
    """The limit of ``e``, finite or infinite; ``None`` when it is not
    found or there is none."""
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.core.limits import Limit, limit
    try:
        found = limit(e, var, point)
    except (NotImplementedError, ValueError, PoleError):
        return None
    if found.has(Limit, AccumBounds, NaN, ComplexInfinity) or var in found.free_symbols:
        return None
    if found.has(Infinity, NegativeInfinity) and not isinstance(found, (Infinity, NegativeInfinity)):
        return None
    return found


#: the most steps by which :func:`_times_certificate` moves away from an end
_SHIFTS = 6


def _identically_zero(e: Expr) -> bool:
    from sympy_extras.core.function import expand
    return expand(e) == 0


def _times_certificate(e: Expr, g: Expr, var: Symbol, point: Expr) -> Optional[Expr]:
    """``e*g`` at ``var = point`` where the rational certificate ``g`` has a
    pole for all the parameters (``None`` elsewhere, the substitution
    being right there): the term at ``point`` written as ``e(point - d)``
    times the ratios ``e(k + 1)/e(k)`` in between (or ``e(point + d)``
    divided by them), whose zero cancels the pole of ``g``; ``d`` is the
    first shift for which the term there is a number neither 0 nor
    infinite, no ratio in between has a pole and the cancelled product has
    none at ``point``. ``None`` when there is none."""
    from sympy_extras.polys.polytools import cancel
    gn, gd = cancel(g).as_numer_denom()
    if not gd.has(var) or not _identically_zero(as_expr(gd.subs(var, point))):
        return None
    ratio = hypersimp(e, var)
    if ratio is None:
        return None
    rn, rd = cancel(ratio).as_numer_denom()

    def regular(p: Expr, at: Expr) -> bool:
        return not _identically_zero(as_expr(p.subs(var, at)))

    for d in range(1, _SHIFTS + 1):
        for down in (True, False):
            if down:
                # e(point) = e(point - d)*r(point - d)*...*r(point - 1)
                steps = [point - j for j in range(1, d + 1)]
                if not all(regular(rd, s) for s in steps):
                    continue
                factor = _mul_all([as_expr(ratio.subs(var, var - j)) for j in range(1, d + 1)])
                start = point - d
            else:
                # e(point) = e(point + d)/(r(point)*...*r(point + d - 1))
                steps = [point + j for j in range(d)]
                if not all(regular(rd, s) and regular(rn, s) for s in steps):
                    continue
                factor = ONE / _mul_all([as_expr(ratio.subs(var, var + j)) for j in range(d)])
                start = point + d
            term = as_expr(e.subs(var, start))
            if term.has(NaN, ComplexInfinity, Infinity, NegativeInfinity) or term.is_zero is True or term == 0:
                continue
            cn, cd = cancel(gn * factor / gd).as_numer_denom()
            if not regular(cd, point):
                continue
            return as_expr(cn.subs(var, point)) / as_expr(cd.subs(var, point)) * term
    return None


def _mul_all(factors: list[Expr]) -> Expr:
    """The product of ``factors``."""
    from sympy_extras.core.mul import mul
    return mul(*factors)


# PORTED FROM SYMPY: sympy/concrete/gosper.py:gosper_sum (its definite part)
def gosper_definite(e: Expr, g: Expr, limits: tuple[Symbol, Expr, Expr]) -> Optional[Expr]:
    """The definite sum of ``e`` over ``(var, a, b)`` from its Gosper
    certificate ``g`` (:func:`gosper_term`): ``G(b + 1) - G(a)`` with
    ``G = g*e``, by limits at infinity and where a substitution gives
    ``nan``; ``None`` when the limits fail. Valid for the values of the
    parameters at which ``g`` has no pole (``eval_sum_symbolic`` adds the
    cases of the others)."""
    from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial
    from sympy_extras.functions.special.gamma_functions import Gamma
    from sympy_extras.polys.polytools import cancel, factor
    var, a, b = limits
    # (the certificate cancelled: (k**3/3 - k/3)/(k**2 + k) for binomial(-k, 2) has no pole at k = 0, where its
    # substitution gave nan, and the limit taken instead was 0 at a symbolic upper end: the sum from 0 to N was 0
    # instead of N*(N + 1)*(N + 2)/6, sympy/sympy#32058 SE5)
    g = cancel(g)
    upper, lower = e * (g + 1), e * g
    # (an end where the certificate has a pole for all the parameters and the term is 0, as a 0*oo: the
    # substitution gave 0, and the sum of binomial(n - k, 2) from 0 to n - 1 was 0 instead of binomial(n + 1, 3),
    # sympy/sympy#32058 SE4)
    if b.is_finite is True:
        at_b = _times_certificate(e, g, var, b)
        if at_b is not None:
            upper = at_b + as_expr(e.subs(var, b))
    if a.is_finite is True:
        at_a = _times_certificate(e, g, var, a)
        if at_a is not None:
            lower = at_a
    result = difference_at_bounds(upper, lower, limits)
    if isinstance(result, NaN):
        from sympy_extras.core.limits import limit
        try:
            result = limit(e * (g + 1), var, b) - limit(e * g, var, a)
        except NotImplementedError:
            result = None
    if result is None:
        return None
    factored = factor(result)
    if isinstance(result, Add) and any(
            isinstance(node, Pow) and node.exp.is_negative is True and node.has(Gamma, RisingFactorial, Factorial)
            and node.free_symbols - a.free_symbols - b.free_symbols for node in factored.atoms(Pow)):
        # the two terms apart: over a common denominator the sum of gamma(b + k)/gamma(c + k) from 1 to n has the
        # factor gamma(c + 1) in both parts, undefined at c = -1, where the sum is not
        return add(*[factor(term) for term in result.args if isinstance(term, Expr)])
    return factored
