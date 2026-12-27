r"""Linear recurrences whose coefficients are rational functions of `c^n`.

A recurrence

.. math:: p_d(c^n)\, y(n + d) + \cdots + p_0(c^n)\, y(n) = f(n, c^n),

with `p_i` rational functions of `Q = c^n` (``c`` free of `n`, a symbol or
a number) and a right-hand side polynomial in `n` and rational in `Q`, is
a linear `q`-difference equation for `q = c`: with `y(n) = Y(n, Q)`, the
shift `n \to n + 1` sends `Q` to `cQ`. Its solutions which are
polynomials in `n` with coefficients rational in `Q` are found here, the
`q`-analogue of the rational solutions of Abramov [1]_ (`q`-difference
equations, section 4 there) combined with Karr's degree bound in the
`\Sigma`-extension `n` [2]_:

1. the coefficients are brought to polynomials `a_i(Q)`; a pole of a
   rational solution away from `Q = 0` lies on a `q`-orbit joining a root
   of `A(Q) = a_d(c^{-d} Q)` to one of `B(Q) = a_0(Q)`; with the
   `q`-dispersion set `H = \{h \ge 0 : \gcd(A(Q), B(c^h Q)) \ne 1\}`
   (searched up to :data:`_MAX_DISPERSION`), the universal denominator
   is built as in the shift case, `g = \gcd(A(Q), B(c^h Q))` for `h` in
   `H` from the largest, `U \leftarrow U \prod_{i=0}^{h} g(c^{-i} Q)`,
   `A \leftarrow A/g`, `B \leftarrow B/g(c^{-h} Q)`;
2. the powers of `Q` in a solution `P(n, Q)/U(Q)`, `P` a Laurent
   polynomial in `Q`, are bounded at `Q = 0` and at `Q = \infty` by the
   indicial equations `\sum_i a_{i,v} X^i = 0` of the lowest (highest)
   terms, whose roots `X = c^\mu` give the possible exponents `\mu`
   (searched in `|\mu| \le` :data:`_MAX_EXPONENT`), and by the right-hand
   side;
3. the degree in `n` is at most the degree of the right-hand side plus
   the order;
4. the coefficients of `P` solve a linear system over the rational
   functions of ``c`` and the parameters: a particular solution and the
   basis of the homogeneous ones.

The solutions returned satisfy the equation identically in `n` and `Q`
(the linear system is the equation itself); the search bounds of 1 and 2
only limit which equations are solved. The coefficients must be free of
`n` once `c^n` is `Q` (the pure `q` case): mixed coefficients
(polynomial in `n` and `Q` together) are not handled.

The module is written on the core and imports no SymPy.

References
==========

.. [1] S. A. Abramov, Rational solutions of linear difference and
   q-difference equations with polynomial coefficients, ISSAC 1995,
   285–289.
.. [2] M. Karr, Summation in finite terms, J. ACM 28 (1981) 305-350.
"""
from __future__ import annotations

import itertools
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, gcd

__all__ = ['QForm', 'q_form', 'q_polynomial_solutions', 'q_integer_zeros', 'q_normalized']

#: numbers for the names of the dummies (the typed polynomials identify their symbols by name)
_COUNTER: Final = itertools.count()

#: the largest q-dispersion searched for the universal denominator
_MAX_DISPERSION: Final[int] = 24

#: the largest exponent ``|mu|`` of ``c**mu`` searched among the roots of the indicial equations
_MAX_EXPONENT: Final[int] = 24


class QForm:
    """A recurrence ``sum coefficients[i] y(n + i) = rhs`` with ``c**(j*n +
    k)`` written ``Q**j*c**k``: ``coefficients`` rational in ``Q`` (free of
    ``n``), ``rhs`` polynomial in ``n`` and rational in ``Q``."""

    def __init__(self, base: Expr, q: Dummy, coefficients: list[Expr], rhs: Expr) -> None:
        self.base = base
        self.q = q
        self.coefficients = coefficients
        self.rhs = rhs


def _linear_exponent(e: Expr, n: Symbol) -> Optional[tuple[int, int]]:
    """``(j, k)`` with ``e = j*n + k``, ``j != 0`` and ``k`` integers."""
    slope = expand(e).diff(n)
    rest = expand(e - slope*n)
    if isinstance(slope, Integer) and slope != 0 and isinstance(rest, Integer):
        return slope.p, rest.p
    return None


def q_form(coefficients: Sequence[ExprLike], rhs: ExprLike, n: Symbol, mixed: bool = False) -> Optional[QForm]:
    """The recurrence as a :class:`QForm` when its coefficients contain
    powers ``c**(j*n + k)`` of one base ``c`` free of ``n`` (``j``, ``k``
    integers) and no other ``n`` once they are written ``Q**j*c**k``, and
    its right-hand side is polynomial in ``n`` and rational in ``Q``;
    ``None`` otherwise. With ``mixed``, the coefficients may be rational
    in ``n`` too (an expression to rewrite, not a recurrence to solve)."""
    exprs = [to_expr(e) for e in coefficients] + [to_expr(rhs)]
    base: Optional[Expr] = None
    for e in exprs:
        for node in e.atoms(Pow):
            if not isinstance(node, Pow) or n not in node.exp.free_symbols:
                continue
            if n in node.base.free_symbols or _linear_exponent(node.exp, n) is None:
                return None
            if base is not None and node.base != base:
                return None
            base = node.base
    if base is None or base in (Integer(0), Integer(1), Integer(-1)):
        return None
    q = Dummy('Q_q%d' % next(_COUNTER))
    rule: dict[Basic, Basic] = {}
    for e in exprs:
        for node in e.atoms(Pow):
            if isinstance(node, Pow) and n in node.exp.free_symbols:
                found = _linear_exponent(node.exp, n)
                if found is not None:
                    rule[node] = q**found[0]*base**found[1]
    written = [cancel(to_expr(e.xreplace(rule))) for e in exprs[:-1]]
    right = cancel(to_expr(exprs[-1].xreplace(rule)))
    if any((n in c.free_symbols and not mixed) or c.is_rational_function(q) is not True for c in written):
        return None
    numerator, denominator = right.as_numer_denom()
    if n in denominator.free_symbols or not numerator.is_polynomial(n) or right.is_rational_function(q) is not True:
        return None
    return QForm(base, q, written, right)


def _poly(e: Expr, q: Dummy) -> Optional[Poly]:
    try:
        return Poly(e, q)
    except (BasePolynomialError, ValueError, TypeError):
        return None


def _without_powers_of_q(e: Expr, q: Dummy) -> Expr:
    """``e`` divided by the largest power of ``q`` dividing it."""
    p = _poly(e, q)
    if p is None:
        return e
    coefficients = p.all_coeffs()[::-1]
    k = 0
    while k < len(coefficients) - 1 and coefficients[k] == 0:
        k += 1
    return cancel(e/q**k) if k else e


def _universal_denominator(a: list[Expr], q: Dummy, c: Expr) -> Expr:
    """The universal denominator (step 1 of the module documentation)."""
    d = len(a) - 1
    A = _without_powers_of_q(cancel(a[d].subs(q, q*c**(-d))), q)
    B = _without_powers_of_q(a[0], q)
    dispersions: list[int] = []
    for h in range(_MAX_DISPERSION + 1):
        g = gcd(A, cancel(B.subs(q, q*c**h)))
        if g.has(q):
            dispersions.append(h)
    U: Expr = Integer(1)
    for h in sorted(dispersions, reverse=True):
        g = gcd(A, cancel(B.subs(q, q*c**h)))
        if not g.has(q):
            continue
        A = cancel(A/g)
        B = cancel(B/g.subs(q, q*c**(-h)))
        U = U*mul(*[g.subs(q, q*c**(-i)) for i in range(h + 1)])
    return cancel(U)


def _exponents(a: list[Expr], q: Dummy, c: Expr, at_zero: bool) -> list[int]:
    """The exponents ``mu`` with ``c**mu`` a root of the indicial equation
    at ``Q = 0`` (``at_zero``) or at infinity, and the valuation (degree)
    of the coefficients there."""
    terms: list[tuple[int, Expr, int]] = []
    for i, coefficient in enumerate(a):
        p = _poly(coefficient, q)
        if p is None or p.is_zero:
            continue
        values = p.all_coeffs()[::-1]
        if at_zero:
            k = next(j for j, v in enumerate(values) if v != 0)
        else:
            k = len(values) - 1
        terms.append((i, values[k], k))
    if not terms:
        return []
    extreme = min(k for _, _, k in terms) if at_zero else max(k for _, _, k in terms)
    X = Dummy('X')
    indicial = add(*[v*X**i for i, v, k in terms if k == extreme])
    return [mu for mu in range(-_MAX_EXPONENT, _MAX_EXPONENT + 1)
            if cancel(indicial.subs(X, c**mu)) == 0]


def _extreme_degree(a: list[Expr], q: Dummy, at_zero: bool) -> int:
    degrees: list[int] = []
    for coefficient in a:
        p = _poly(coefficient, q)
        if p is None or p.is_zero:
            continue
        values = p.all_coeffs()[::-1]
        degrees.append(next(j for j, v in enumerate(values) if v != 0) if at_zero else len(values) - 1)
    return min(degrees) if at_zero else max(degrees)


def q_polynomial_solutions(form: QForm, n: Symbol) -> Optional[tuple[Expr, list[Expr]]]:
    """``(particular, basis)``: a solution of the recurrence and a basis of
    the solutions of its homogeneous part, polynomials in ``n`` with
    coefficients rational in ``Q`` (module documentation), written with
    ``c**n``; ``None`` when the equation has no such particular solution.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.qrecurr import q_form, q_polynomial_solutions
    >>> n, c = Symbol('n'), Symbol('c')
    >>> form = q_form([-c**n, 1], 1, n)        # y(n + 1) = c**n*y(n) + 1
    >>> form is not None
    True
    >>> q_polynomial_solutions(form, n) is None
    True
    >>> form = q_form([-c, 1], c**n, n)        # y(n + 1) = c*y(n) + c**n
    >>> q_polynomial_solutions(form, n)
    (c**n*n/c, [c**n])
    """
    q, c = form.q, form.base
    denominators = [together_denominator(e) for e in form.coefficients + [form.rhs]]
    common: Expr = Integer(1)
    for den in denominators:
        common = cancel(common*den/gcd(common, den))
    a = [cancel(e*common) for e in form.coefficients]
    right = cancel(form.rhs*common)
    while a and a[-1] == 0:
        a.pop()
    order = len(a) - 1
    if order < 1 or a[0] == 0:
        return None
    # (the denominator of the right-hand side is in ``common``: the coefficients carry it)
    U = _universal_denominator(a, q, c)
    v0, D0 = _extreme_degree(a, q, True), _extreme_degree(a, q, False)
    lows = _exponents(a, q, c, True)
    highs = _exponents(a, q, c, False)
    rhs_poly_n = _poly_in(right, n)
    if right != 0:
        terms = Add.make_args(expand(right))
        rhs_q = [t.as_independent(q, as_Add=False)[1] for t in terms]
        valuations = [_q_exponent(m, q) for m in rhs_q]
        if any(v is None for v in valuations):
            return None
        lows.append(min(v for v in valuations if v is not None) - v0)
        highs.append(max(v for v in valuations if v is not None) - D0)
    if not lows or not highs:
        return None
    U_degree = Poly(U, q).degree() if U.has(q) else 0
    lo, hi = min(lows), max(highs) + U_degree
    if hi < lo:
        return None
    e = rhs_poly_n + order
    unknowns: list[Dummy] = [Dummy('u') for _ in range((e + 1)*(hi - lo + 1))]
    P = add(*[u*n**k*q**j for u, (k, j) in zip(unknowns, [(k, j) for k in range(e + 1) for j in range(lo, hi + 1)])])
    shifted_U = [cancel(U.subs(q, q*c**i)) for i in range(order + 1)]
    W: Expr = Integer(1)
    for s in shifted_U:
        W = cancel(W*s/gcd(W, s))
    total = add(*[a[i]*P.subs({n: n + i, q: q*c**i})*cancel(W/shifted_U[i]) for i in range(order + 1)]) \
        - right*W
    total = expand(total*q**max(0, -lo))
    rows: dict[tuple[Expr, ...], dict[int, Expr]] = {}
    constant_terms: dict[tuple[Expr, ...], Expr] = {}
    index = {u: i for i, u in enumerate(unknowns)}
    for term in Add.make_args(total):
        independent, dependent = term.as_independent(*unknowns, as_Add=False)
        scalar, monomial = independent.as_independent(n, q, as_Add=False)
        key = (monomial,)
        if dependent == 1:
            constant_terms[key] = constant_terms.get(key, Integer(0)) + scalar
            rows.setdefault(key, {})
            continue
        if not isinstance(dependent, Dummy) or dependent not in index:
            return None
        row = rows.setdefault(key, {})
        row[index[dependent]] = row.get(index[dependent], Integer(0)) + scalar
    from .recurr import _row_reduce
    columns = len(unknowns)
    matrix = [[row.get(j, Integer(0)) for j in range(columns)] + [-constant_terms.get(key, Integer(0))]
              for key, row in rows.items()]
    reduced, pivots = _row_reduce(matrix)
    if columns in pivots:
        return None
    free = [f for f in range(columns) if f not in pivots]
    back: dict[Basic, Basic] = {q: c**n}

    def written(vector: dict[int, Expr]) -> Expr:
        numerator_ = add(*[vector.get(i, Integer(0))*m for i, m in enumerate(
            [n**k*q**j for k in range(e + 1) for j in range(lo, hi + 1)])])
        return to_expr(cancel(numerator_/U).xreplace(back))

    particular: dict[int, Expr] = {column: reduced[at][columns] for at, column in enumerate(pivots)}
    basis: list[Expr] = []
    for f in free:
        vector: dict[int, Expr] = {f: Integer(1)}
        for at, column in enumerate(pivots):
            vector[column] = -reduced[at][f]
        basis.append(written(vector))
    return written(particular), basis


def together_denominator(e: Expr) -> Expr:
    """The denominator of ``e`` written as one fraction."""
    return cancel(e).as_numer_denom()[1]


def _poly_in(e: Expr, n: Symbol) -> int:
    """The degree of ``e`` in ``n`` (``0`` when free of it)."""
    if n not in e.free_symbols:
        return 0
    return Poly(expand(e), n).degree()


def _q_exponent(monomial: Expr, q: Dummy) -> Optional[int]:
    """``k`` with ``monomial = q**k`` (times a factor free of ``q``)."""
    k = 0
    for factor in Mul.make_args(monomial):
        if factor == q:
            k += 1
        elif isinstance(factor, Pow) and factor.base == q and isinstance(factor.exp, Integer):
            k += factor.exp.p
        elif factor.has(q):
            return None
    return k


def q_normalized(e: Expr, n: Symbol) -> Expr:
    """``e``, a rational function of ``n`` and of the powers ``c**(j*n +
    k)`` of one base, as one factored fraction in ``c**n`` (``e`` as it is
    otherwise)."""
    from sympy_extras.polys.polytools import factor
    form = q_form([e], Integer(0), n, mixed=True)
    if form is None:
        return e
    back: dict[Basic, Basic] = {form.q: form.base**n}
    try:
        return to_expr(factor(form.coefficients[0]).xreplace(back))
    except (BasePolynomialError, ValueError, TypeError):
        return e


def q_integer_zeros(e: Expr, n: Symbol, limit: int) -> Optional[list[int]]:
    """The integers ``0 <= m < limit`` at which ``e``, a rational function
    of ``n`` and of powers ``c**(j*n + k)``, has a zero of its numerator
    for every value of ``c``; ``None`` when ``e`` is not of that form."""
    if n not in e.free_symbols:
        return []
    form = q_form([e], Integer(0), n)
    if form is None:
        return None
    numerator = form.coefficients[0].as_numer_denom()[0]
    return [m for m in range(limit) if cancel(numerator.subs(form.q, form.base**m)) == 0]
