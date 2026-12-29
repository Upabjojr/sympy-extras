"""Zeilberger's algorithm (creative telescoping) for definite sums of
hypergeometric terms, and Wilf–Zeilberger certificates.

For a term `F(n, k)` hypergeometric in both `n` and `k`, the algorithm
finds polynomials `a_0(n), \\ldots, a_J(n)`, not all zero, and a rational
function `R(n, k)` with

.. math::

    \\sum_{j=0}^{J} a_j(n) F(n + j, k) = G(n, k + 1) - G(n, k),
    \\qquad G(n, k) = R(n, k) F(n, k):

the left-hand side is a hypergeometric term in `k` whose Gosper
representation is computed with the `a_j` as unknowns, so that Gosper's
equation becomes a linear system for the `a_j` and the coefficients of the
unknown polynomial (Zeilberger's *parametrised Gosper algorithm*). Summing
over `k` gives a linear recurrence with polynomial coefficients for the
definite sum `S(n) = \\sum_k F(n, k)`, which
:func:`~sympy_extras.solvers.recurr.rsolve_linear` solves in closed form
when a hypergeometric or d'Alembertian solution exists. With `J = 1`,
`a_0 = -1`, `a_1 = 1` (after dividing `F` by a conjectured closed form
`f(n)`), `R` is the Wilf–Zeilberger certificate proving
`\\sum_k F(n, k) = f(n)`.

SymPy has Gosper's algorithm (:func:`sympy.gosper_sum`) for indefinite
sums and evaluates definite hypergeometric sums through closed forms of
hypergeometric functions (:func:`sympy.summation`); it has no creative
telescoping, so sums such as `\\sum_k (-1)^k \\binom{2n}{k}^3` (Dixon) or
`\\sum_k \\binom{n}{k}^2 \\binom{n+k}{k}^2` (Apéry) get no recurrence.

The module works on the expressions of the core
(:mod:`sympy_extras.core`: the native functions, polynomials,
simplifications, sums, products and limits, the native recurrence solver)
and takes and returns them; it imports no SymPy. Only the isolated values
of the parameters go through SymPy at the call, for summands with
parameters other than the limit
(:func:`~sympy_extras.concrete.karr._with_special_values`).
:mod:`~sympy_extras.concrete.zeilberger_sympy` is its face on SymPy
expressions.

References
==========

.. [PWZ] M. Petkovšek, H. Wilf, D. Zeilberger, A = B, A K Peters (1996),
   chapters 6 and 7.
.. [Koepf] W. Koepf, Hypergeometric Summation, Vieweg (1998), chapter 7.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional, Sequence, Union

from sympy_extras.core.parameters import evaluating
from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import AppliedUndef, DefinedFunction, Function, count_ops, diff, expand
from sympy_extras.core.limits import limit
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, Rational, pi
from sympy_extras.core.power import sqrt
from sympy_extras.core.logic import true
from sympy_extras.core.relational import Eq, ge
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.combinatorial.factorials import Binomial, Factorial, FallingFactorial, RisingFactorial
from sympy_extras.functions.elementary.piecewise import piecewise
from sympy_extras.functions.special.gamma_functions import Gamma, gamma
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel, factor, factor_list, gcd_list, lcm_list
from sympy_extras.settings import settings
from sympy_extras.simplify.gammasimp import combsimp, gammasimp
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers.recurr import _row_reduce, rsolve_linear

from .expr_with_limits import Product, Sum
from .gosper import _UPoly, gosper_normal
from ._sum_checks import term_at, value_at as value_at_point, with_cases_at_joint_points
from .karr import SumPoint, _with_special_values, summation
from .products import product

__all__ = ['zeilberger', 'wz_certificate', 'wz_prove', 'zeilberger_sum', 'Telescoper', 'creative_telescoping_sum']

ZERO: Final[Integer] = Integer(0)
ONE: Final[Integer] = Integer(1)
HALF: Final[Rational] = Rational(1, 2)
THIRD: Final[Rational] = Rational(1, 3)

#: the errors of the native algebra on input it does not handle
_Failures = (ValueError, TypeError, NotImplementedError, AttributeError, BasePolynomialError)


class Telescoper:
    """The output of Zeilberger's algorithm for a term ``F(n, k)``.

    Attributes
    ==========

    coefficients : list of Expr
        The polynomials ``a_0(n), ..., a_J(n)`` of the recurrence.
    certificate : Expr
        The rational function ``R(n, k)`` with ``G = R*F``.
    term, n, k
        The input.
    """

    def __init__(self, term: Expr, n: Symbol, k: Symbol, coefficients: list[Expr], certificate: Expr) -> None:
        self.term: Final[Expr] = term
        self.n: Final[Symbol] = n
        self.k: Final[Symbol] = k
        self.coefficients: Final[list[Expr]] = coefficients
        self.certificate: Final[Expr] = certificate

    @property
    def order(self) -> int:
        return len(self.coefficients) - 1

    def recurrence(self, name: str = 'S') -> Expr:
        """The recurrence ``sum_j a_j(n) S(n + j)`` satisfied by the sum
        over ``k`` (with natural boundaries), as an expression in the
        function ``S(n)``."""
        f = Function(name)
        return add(*[a*f(self.n + j) for j, a in enumerate(self.coefficients)])

    def check(self) -> bool:
        """Verify ``sum_j a_j F(n + j, k) = G(n, k + 1) - G(n, k)`` by
        simplification."""
        n, k, F = self.n, self.k, self.term
        lhs = add(*[a*F.subs(n, n + j) for j, a in enumerate(self.coefficients)])
        G = self.certificate*F
        difference = combsimp((lhs - G.subs(k, k + 1) + G)/F, generic=True)
        return simplify(difference) == ZERO

    def __repr__(self) -> str:
        return "Telescoper(%s, %s)" % (self.coefficients, self.certificate)


def _rational_ratio(f: Expr, g: Expr, k: Symbol) -> Optional[Expr]:
    """``f/g`` as a rational function of ``k``, or ``None``."""
    ratio = cancel(combsimp(f/g, generic=True))
    if ratio.is_rational_function(k) is not True:
        # a second attempt through the hypergeometric simplifier
        try:
            ratio = cancel(combsimp(ratio.rewrite(Gamma), generic=True))
        except _Failures:
            return None
        if ratio.is_rational_function(k) is not True:
            return None
    return ratio


def _gosper_degree_bound(A: _UPoly, B_shifted: _UPoly, degree_c: int) -> int:
    """The bound of Gosper's algorithm on the degree of the polynomial
    solution ``f`` of ``A(k) f(k+1) - B(k-1) f(k) = c(k)``."""
    da, db = A.degree(), B_shifted.degree()
    if da != db or cancel(A.lc() - B_shifted.lc()) != ZERO:
        return degree_c - max(da, db)
    m = da
    candidates = [degree_c - m + 1]
    if m >= 1:
        d0 = cancel((B_shifted.nth(m - 1) - A.nth(m - 1))/A.lc())
        if isinstance(d0, Integer) and d0.p >= 0:
            candidates.append(d0.p)
    return max(candidates)


def zeilberger(term: ExprLike, n: Symbol, k: Symbol, max_order: int = 4, min_order: int = 0) -> Optional[Telescoper]:
    """Zeilberger's algorithm: a recurrence in ``n`` for the sum over ``k``
    of a term hypergeometric in ``n`` and ``k``, with its certificate. The
    orders ``min_order`` to ``max_order`` are tried in turn; ``None`` when
    no recurrence of those orders exists.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete.zeilberger import zeilberger
    >>> n, k = symbols('n k', integer=True)
    >>> Z = zeilberger(binomial(n, k), n, k)
    >>> Z.coefficients, Z.certificate
    ([-2, 1], k/(k - n - 1))
    >>> Z.recurrence()
    -2*S(n) + S(n + 1)
    >>> zeilberger(binomial(n, k)**2, n, k).coefficients
    [-2*(2*n + 1), n + 1]
    """
    F = to_expr(term)
    r = _rational_ratio(F.subs(k, k + 1), F, k)
    if r is None:
        raise ValueError("%s is not hypergeometric in %s" % (F, k))
    ratios: list[Expr] = []
    for j in range(max_order + 1):
        s = _rational_ratio(F.subs(n, n + j), F, k)
        if s is None:
            raise ValueError("%s is not hypergeometric in %s" % (F, n))
        ratios.append(s)
    for J in range(min_order, max_order + 1):
        result = _telescope(F, n, k, r, ratios[:J + 1])
        if result is not None:
            return result
    return None


def _telescope(F: Expr, n: Symbol, k: Symbol, r: Expr, ratios: list[Expr]) -> Optional[Telescoper]:
    J = len(ratios) - 1
    a: list[Symbol] = [Dummy('a%d' % j) for j in range(J + 1)]
    # sum_j a_j F(n+j, k) = F(n, k) P(k)/D(k)
    numerators = [s.as_numer_denom()[0] for s in ratios]
    denominators = [s.as_numer_denom()[1] for s in ratios]
    D = lcm_list(denominators)
    P = add(*[a[j]*cancel(numerators[j]*D/denominators[j]) for j in range(J + 1)])
    try:
        P_poly = _UPoly.of(P, k)
    except ValueError:
        return None
    # the ratio of the term without P: r(k) D(k)/D(k+1)
    rho = cancel(r*D/D.subs(k, k + 1))
    num, den = rho.as_numer_denom()
    try:
        A, B, C = gosper_normal(num, den, k)
    except _Failures:
        return None
    B_shift = B.shift(Integer(-1))
    degree_c = C.degree() + P_poly.degree()
    d = _gosper_degree_bound(A, B_shift, degree_c)
    # d < 0 leaves f = 0: the shifts of the term in n may still be
    # linearly dependent over K(n) (sum_j a_j F(n+j, k) = 0, certificate 0),
    # as for F = n! (-1)**k/k!, whose sum satisfies S(n+1) - (n+1) S(n) =
    # (-1)**(n+1) through the boundary term alone
    f_coefficients: list[Symbol] = [Dummy('f%d' % i) for i in range(max(d, -1) + 1)]
    f = add(*[c*k**i for i, c in enumerate(f_coefficients)])
    equation = A.as_expr(k)*f.subs(k, k + 1) - B_shift.as_expr(k)*f - C.as_expr(k)*P
    unknowns: list[Symbol] = [*f_coefficients, *a]
    try:
        rows = _UPoly.of(equation, k).c
    except ValueError:
        return None
    matrix = [[cancel(diff(row, u)) for u in unknowns] for row in rows]
    for vector in _nullspace(matrix, len(unknowns)):
        values = _normalized([cancel(v) for v in vector], len(f_coefficients), n)
        coefficients = values[len(f_coefficients):]
        if all(c == ZERO for c in coefficients):
            continue
        f_value = add(*[c*k**i for i, c in enumerate(values[:len(f_coefficients)])])
        certificate = factor(cancel(B_shift.as_expr(k)*f_value/(C.as_expr(k)*D)))
        return Telescoper(F, n, k, [factor(c) for c in coefficients], certificate)
    return None


def _nullspace(rows: list[list[Expr]], columns: int) -> list[list[Expr]]:
    """The basis of the null space of a matrix of rational functions read
    from its reduced row echelon form, the free coordinate one (SymPy's
    ``Matrix.nullspace``), over the rational functions of its symbols;
    over the expressions (:func:`~sympy_extras.solvers.recurr._row_reduce`)
    when an entry is not a rational function."""
    symbols = sorted({s for row in rows for e in row for s in e.free_symbols if isinstance(s, Symbol)},
                     key=lambda s: s.sort_key())
    names = ['_zn%d' % i for i in range(len(symbols))] or ['_zn']
    renamed: dict[Expr, Expr] = {s: Symbol(name) for s, name in zip(symbols, names)}
    restored: dict[Expr, Expr] = {Symbol(name): s for s, name in zip(symbols, names)}
    field = SparseFractionField(RationalPolynomialRing(names))
    try:
        converted: list[list[SparseFracElement[Fraction]]] = [[field.from_expr(e.xreplace(renamed)) for e in row]
                                                              for row in rows]
    except _Failures:
        return _expression_nullspace(rows, columns)
    return [[field.to_expr(v).xreplace(restored) for v in vector] for vector in field.nullspace(converted, columns)]


def _expression_nullspace(rows: list[list[Expr]], columns: int) -> list[list[Expr]]:
    """:func:`_nullspace` over the expressions."""
    reduced, pivots = _row_reduce(rows)
    basis: list[list[Expr]] = []
    for free in range(columns):
        if free in pivots:
            continue
        vector: list[Expr] = [ZERO]*columns
        vector[free] = ONE
        for row, pivot in enumerate(pivots):
            vector[pivot] = -reduced[row][free]
        basis.append(vector)
    return basis


def _normalized(values: list[Expr], nf: int, n: Symbol) -> list[Expr]:
    """The solution scaled so that the recurrence coefficients are
    polynomials in ``n`` without a common factor."""
    coefficients = values[nf:]
    denominators = [c.as_numer_denom()[1] for c in coefficients if c != ZERO]
    if not denominators:
        return values
    scale = lcm_list(denominators)
    scaled = [cancel(v*scale) for v in values]
    numerators = [c for c in scaled[nf:] if c != ZERO]
    if numerators and all(c.is_polynomial(n) is True for c in numerators):
        common = gcd_list(numerators)
        if common != ZERO and common != ONE:
            scaled = [cancel(v/common) for v in scaled]
    return scaled


def wz_certificate(term: ExprLike, closed_form: ExprLike, n: Symbol, k: Symbol) -> Optional[Expr]:
    """The Wilf–Zeilberger certificate ``R(n, k)`` proving
    ``sum_k term(n, k) == closed_form(n)``: with ``F = term/closed_form``,
    ``F(n + 1, k) - F(n, k) = G(n, k + 1) - G(n, k)`` for ``G = R F``.
    ``None`` when there is no such rational function (the identity may
    still hold, but not in a WZ-provable form).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete.zeilberger import wz_certificate
    >>> n, k = symbols('n k', integer=True)
    >>> wz_certificate(binomial(n, k), 2**n, n, k)
    k/(2*(k - n - 1))
    """
    F = to_expr(term)/to_expr(closed_form)
    Z = zeilberger(F, n, k, max_order=1, min_order=1)
    if Z is None:
        return None
    a0, a1 = Z.coefficients
    if cancel(a0/a1) != Integer(-1):
        return None
    return factor(cancel(Z.certificate/a1))


def wz_prove(term: ExprLike, closed_form: ExprLike, n: Symbol, k: Symbol, n0: int = 0) -> Optional[bool]:
    """Prove ``sum_k term(n, k) == closed_form(n)`` for ``n >= n0`` with a
    WZ certificate (the sum over all integers ``k``, the term vanishing
    outside a finite range): ``True`` when a certificate exists and the
    identity holds at ``n0``, ``None`` when no certificate is found,
    ``False`` when the identity fails at ``n0`` or at one of the next two
    values (where the sums are compared too: the certificate does not see
    a boundary term which does not vanish).

    The other symbols are parameters: the identity is proved for their
    generic values, and holds wherever both sides are defined when, as
    for the binomials of a parameter, the sums are rational functions of
    them (the certificate may have poles at isolated values of the
    parameters, ``a + b = n`` for Vandermonde's identity, where the
    identity still holds).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial, factorial, rf
    >>> from sympy_extras.concrete.zeilberger import wz_prove
    >>> n, k = symbols('n k', integer=True)
    >>> wz_prove(binomial(n, k), 2**n, n, k)
    True
    >>> wz_prove(binomial(n, k)**2, binomial(2*n, n), n, k)
    True

    With parameters (Vandermonde's identity, the binomial theorem):

    >>> a, b, x = symbols('a b x')
    >>> wz_prove(binomial(a, k)*binomial(b, n - k), binomial(a + b, n), n, k)
    True
    >>> wz_prove(binomial(n, k)*x**k, (1 + x)**n, n, k)
    True
    >>> wz_prove((-1)**k*binomial(n, k)/(k + a), factorial(n)/rf(a, n + 1), n, k)
    True

    A certificate, but a wrong value at ``n0``:

    >>> wz_prove(binomial(n, k), 2**(n + 1), n, k)
    False
    """
    R = wz_certificate(term, closed_form, n, k)
    if R is None:
        return None
    term_, closed = to_expr(term), to_expr(closed_form)
    F = term_/closed
    if not _wz_identity(F, R, n, k):
        return None
    # the base case, and the two next values, summed over the support
    for v in range(n0, n0 + 3):
        base = _finite_sum(term_, k, n, v)
        if base is None:
            if v == n0:
                return None
            continue
        difference = base - closed.subs(n, Integer(v))
        if cancel(difference) != ZERO and simplify(difference) != ZERO:
            return False
    return True


def _wz_identity(F: Expr, R: Expr, n: Symbol, k: Symbol) -> bool:
    """Whether ``F(n + 1, k) - F(n, k) = G(n, k + 1) - G(n, k)`` for ``G =
    R*F``: divided by ``F``, an identity of rational functions in the
    shift quotients of ``F`` (the powers ``x**k`` and ``(x + 1)**n`` of a
    parameter are not combined by the simplification of the whole
    difference), else by simplification."""
    try:
        in_n = cancel(combsimp(F.subs(n, n + 1)/F, generic=True))
        in_k = cancel(combsimp(F.subs(k, k + 1)/F, generic=True))
    except _Failures:
        in_n = in_k = ZERO
    if in_n.is_rational_function(n, k) is True and in_k.is_rational_function(n, k) is True:
        if cancel(in_n - 1 - R.subs(k, k + 1)*in_k + R) == ZERO:
            return True
    G = R*F
    return simplify(combsimp((F.subs(n, n + 1) - F - G.subs(k, k + 1) + G)/F, generic=True)) == ZERO


#: the most terms of a base case of :func:`wz_prove` with parameters (each term an expression in them)
_SYMBOLIC_TERMS = 60


def _finite_sum(term: Expr, k: Symbol, n: Symbol, value: int) -> Optional[Expr]:
    """``sum_k term(value, k)`` over the support of the term, found by
    expanding from ``k = 0`` in both directions while the terms are
    nonzero (at most a few hundred terms, or :data:`_SYMBOLIC_TERMS` when
    they are expressions in parameters)."""
    F = term.subs(n, Integer(value))
    total: Expr = ZERO
    symbolic = False
    for direction in (1, -1):
        i = 0 if direction == 1 else -1
        zeros = 0
        while zeros < 3 and abs(i) < (_SYMBOLIC_TERMS if symbolic else 400):
            t = F.subs(k, Integer(i))
            if t.has(k) or t.has(NaN, ComplexInfinity):
                return None
            if not t.is_number:
                symbolic = True
            if t == ZERO:
                zeros += 1
            else:
                zeros = 0
                total = total + t
            i += direction
        if zeros < 3:
            return None
    return total


@evaluating
def zeilberger_sum(term: ExprLike, limits: Sequence[ExprLike], n: Optional[Symbol] = None,
                   max_order: int = 4, special_values: bool = True) -> Optional[Basic]:
    """A closed form of the definite sum ``sum_{k=lo}^{hi} term`` with
    ``lo`` an integer and ``hi`` either ``n`` (plus an integer) or
    ``oo``, through the recurrence of Zeilberger's algorithm (with the
    boundary terms of the telescoping) solved by
    :func:`~sympy_extras.solvers.recurr.rsolve_linear` (hypergeometric
    and d'Alembertian solutions) with the initial values computed
    directly; the recurrence itself (an equation in ``S(n)``) when it
    finds no closed form (with its first values:
    :func:`~sympy_extras.concrete.creative.sum_recurrence`); ``None`` when
    there is no recurrence.

    Examples
    ========

    >>> from sympy_extras.core import symbols, oo
    >>> from sympy_extras.functions import binomial
    >>> from sympy_extras.concrete.zeilberger import zeilberger_sum
    >>> n, k = symbols('n k', integer=True, nonnegative=True)
    >>> zeilberger_sum(binomial(n, k), (k, 0, n))
    2**n
    >>> zeilberger_sum(binomial(n, k)**2, (k, 0, n))
    binomial(2*n, n)
    >>> zeilberger_sum((-1)**k*binomial(2*n, k)**3, (k, 0, 2*n))
    (-1)**n*factorial(3*n)/factorial(n)**3
    >>> zeilberger_sum(binomial(n, k)**2*binomial(n + k, k)**2, (k, 0, n))
    Eq((n + 1)**3*S(n) + (n + 2)**3*S(n + 2) - (2*n + 3)*(17*n**2 + 51*n + 39)*S(n + 1), 0)
    >>> zeilberger_sum(1/(k*(k + 1)), (k, 1, n))
    n/(n + 1)
    >>> zeilberger_sum(1/k, (k, 1, n))
    harmonic(n)

    The closed form is compared with the sums below the first ``n`` of the
    recurrence (the empty sum, and Karr's convention), and holds from the
    first ``n`` where it is not shown wrong; for an ``n`` which may be
    negative:

    >>> m = symbols('m', integer=True)
    >>> zeilberger_sum(binomial(m, k), (k, 0, m))
    Piecewise((2**m, m >= 0), (Sum(binomial(m, k), (k, 0, m)), True))

    With ``special_values`` (the default) a closed form gets a case for
    each isolated value of the parameters of the summand (other than
    ``n``) at which it is undefined, the sum computed again there
    (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`); a
    recurrence gets none, being an identity in the parameters:

    >>> y = symbols('y')
    >>> zeilberger_sum(y**k, (k, 0, m))
    Piecewise((m + 1, Eq(y, 1)), ((y**(m + 1) - 1)/(y - 1), True))
    """
    if len(limits) != 3:
        raise ValueError("the limits of a sum are (k, lo, hi), not %s" % (limits,))
    k_, lo_, hi_ = limits
    k = k_ if isinstance(k_, Symbol) else Symbol(str(k_))
    lo, hi = to_expr(lo_), to_expr(hi_)
    F = to_expr(term)
    if n is None:
        candidates = sorted((s for s in F.free_symbols if s != k and isinstance(s, Symbol)), key=lambda s: s.name)
        inside = [s for s in candidates if hi.has(s)]
        if not inside:
            # the upper limit itself when it is a symbol (the sum of y**k
            # up to n is a sum in n, not in the parameter y)
            inside = [hi] if isinstance(hi, Symbol) and hi != k else candidates
        if len(inside) != 1:
            raise ValueError("the summation variable n must be given")
        n = inside[0]
    solution = _zeilberger_sum(F, k, lo, hi, n, max_order)
    if not special_values or not isinstance(solution, Expr):
        return solution
    n_ = n

    def at_point(point: SumPoint) -> Optional[Expr]:
        return _sum_at_point(F.xreplace(point), k, lo, hi, n_, max_order)

    found = _with_special_values(solution, F, [k, n], [lo, hi], at_point)
    # (a/(a + n), the sum of (-1)**k*binomial(n, k)/binomial(a + k, k) from 0 to n, was 0 at a = 0, n = 0)
    return with_cases_at_joint_points(found, F, k, lo, hi)


def _sum_at_point(F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, max_order: int) -> Optional[Expr]:
    """The sum at a point of the parameters: by :func:`zeilberger_sum`
    (with the cases of the parameters left), else by
    :func:`~sympy_extras.concrete.karr.summation` when Zeilberger's
    algorithm gives no closed form there."""
    try:
        found = zeilberger_sum(F, (k, lo, hi), n, max_order)
    except (ValueError, NotImplementedError):
        found = None
    if isinstance(found, Expr):
        return found
    return summation(F, (k, lo, hi))


def _direct_sum(F: Expr, k: Symbol, lo: Expr, hi: Expr) -> Expr:
    """``Sum(F, (k, lo, hi))`` evaluated (left as a sum where it is not)."""
    return Sum(F, (k, lo, hi)).doit()


def _zeilberger_sum(F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, max_order: int) -> Optional[Basic]:
    """:func:`zeilberger_sum` without the cases of the parameters."""
    Z = zeilberger(F, n, k, max_order=max_order)
    if Z is None:
        return None
    J = Z.order
    # G in a form which is finite where the term vanishes (the certificate
    # may have a pole there)
    G = gammasimp(combsimp(Z.certificate*F, generic=True), generic=True)
    # the telescoping identity summed over k from lo to K = hi(n + J),
    # beyond the range of every S(n + j):
    # sum_j a_j S(n+j) = G(n, K+1) - G(n, lo) - sum_j a_j sum_{k=hi(n+j)+1}^{K} F(n+j, k)
    infinite = isinstance(hi, Infinity)
    if infinite:
        top = limit(G, k, hi)
        if top.has(k):
            return None
        rhs: Expr = top - _value(G, k, lo)
    else:
        K = hi.subs(n, n + J)
        rhs = _value(G, k, K + 1) - _value(G, k, lo)
        for j, a in enumerate(Z.coefficients):
            upper = hi.subs(n, n + j)
            count = simplify(K - upper)
            if not (isinstance(count, Integer) and count.p >= 0):
                return None
            for i in range(1, count.p + 1):
                rhs = rhs - a*F.subs(n, n + j).subs(k, upper + i)
    rhs = simplify(combsimp(rhs, generic=True))
    found = _solved(F, k, lo, hi, n, Z, rhs, infinite, 0)
    if isinstance(found, Expr) or infinite:
        return found
    # known bugs, batch 31: the recurrence summed over the range of S(n) itself (natural boundaries), when the
    # values of G and F beyond it are no help: the sum of binomial(n - k, k) from 0 to n, whose terms vanish for
    # k > n/2, got G(n, n + 3) = -2*(-1)**n*(n + 3) from a limit of gamma functions where binomial(-2, n + 2) is
    # (-1)**n*(n + 3), and no recurrence
    natural = _natural_boundaries(F, G, Z, k, lo, hi, n)
    if natural is None:
        return found
    again = _solved(F, k, lo, hi, n, Z, natural[0], False, natural[1])
    return again if isinstance(again, Expr) or found is None else found


def _solved(F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, Z: Telescoper, rhs: Expr, infinite: bool,
            least: int) -> Optional[Basic]:
    """The sum of ``F`` from ``lo`` to ``hi`` (in ``n``) as the solution of
    the recurrence of ``Z`` with the right-hand side ``rhs``, holding from
    ``n = least`` (the first values computed directly); the recurrence
    when it has no closed form, ``None`` when it is no equation."""
    J = Z.order
    Sfun = Function('S')
    recurrence = add(*[a*Sfun(n + j) for j, a in enumerate(Z.coefficients)]) - rhs
    # initial values, from the first n at which the leading coefficient
    # of the recurrence does not vanish any more
    initial: dict[AppliedUndef, Union[Expr, int]] = {}
    n0 = max(_start(Z.coefficients[-1], n), least)
    for i in range(J):
        value = _direct_sum(F.subs(n, Integer(n0 + i)), k, lo, hi.subs(n, Integer(n0 + i)))
        if isinstance(value, Sum) or (infinite and not value.is_number):
            return _Recurrence(recurrence)
        initial[Sfun(Integer(n0 + i))] = value
    solution: Optional[Expr] = None
    if J == 2 and rhs == ZERO and len(initial) == 2:
        # S(n + 2) = S(n + 1) + S(n): Fibonacci numbers rather than their Binet form (known bugs, batch 31)
        solution = _fibonacci_solution(Z.coefficients, [to_expr(initial[Sfun(Integer(n0 + i))]) for i in range(2)],
                                       n, n0)
    if solution is None and J == 0:
        # the term is Gosper-summable: a_0 S(n) = rhs
        solution = cancel(rhs/Z.coefficients[0])
    elif solution is None and J == 1 and rhs == ZERO and initial:
        # a first order homogeneous recurrence: a product of its ratio
        a0, a1 = Z.coefficients
        idx = Dummy('i', integer=True)
        ratio = cancel(-a0/a1).subs(n, idx)
        prod = product(ratio, (idx, Integer(n0), n - 1))
        if not isinstance(prod, Product):
            solution = to_expr(initial[Sfun(Integer(n0))])*prod
    if solution is None:
        # the hypergeometric and d'Alembertian solutions; a solution
        # which is itself a sum is no closed form
        try:
            solved = rsolve_linear(recurrence, Sfun(n), initial if initial else None)
        except _Failures:
            solved = None
        if solved is not None and not solved.has(Sum, Product):
            solution = solved
    if solution is None:
        return _Recurrence(recurrence)
    solution = _nicer(solution, n)
    if not infinite:
        # gamma(n - a + 1)/gamma(1 - a) as RisingFactorial(1 - a, n), defined at the integers a > 0: the sum of
        # (-1)**k*RisingFactorial(a, k)*binomial(n, k)/factorial(k) from 1 to n was -1 at a = 1, n = 0 (an empty sum)
        from ._sum_checks import with_rising_factorials
        solution = with_rising_factorials(solution, n)
    # the closed form is checked at a few values
    for v in range(n0, n0 + J + 3):
        direct = _direct_sum(F.subs(n, Integer(v)), k, lo, hi.subs(n, Integer(v)))
        if isinstance(direct, Sum):
            break
        if simplify(direct - solution.subs(n, Integer(v))) != ZERO:
            # an order-zero recurrence a0 S(n) = rhs would only re-assert
            # the answer the check has just rejected (sympy-extras#33)
            return None if J == 0 else _Recurrence(recurrence)
    if infinite:
        return solution
    # the cases at the zero of the base of a power in n: (-1)**n*a*n*(a - 1)**(n - 1), the sum of
    # k*(-a)**k*binomial(n, k) from 0 to n, is undefined at a = 1, n = 0, an empty sum
    from ._sum_checks import with_cases_at_zero_powers
    return with_cases_at_zero_powers(_below_the_start(solution, F, k, lo, hi, n, n0), F, k, lo, hi)


#: the values of ``n`` below the start of the recurrence at which a closed form is compared with the sum
_BELOW = 6


def _below_the_start(solution: Expr, F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, n0: int) -> Expr:
    """``solution``, the sum of ``F`` from ``lo`` to ``hi(n)`` for ``n >=
    n0``, compared with the sums below ``n0`` (the empty sum, and those of
    Karr's convention); on the condition ``n >= m`` when it is shown wrong
    at ``m - 1``, the unevaluated sum below. The sum of
    ``(-1)**k*binomial(n, k)*binomial(n + k, k)`` from 0 to ``n`` was
    ``(-1)**n``, also at ``n = -1``, where the sum is empty; that of
    ``a**k*k*binomial(n, k)`` from 0 to ``n + 1`` was ``a*n*(a +
    1)**(n - 1)`` at ``n = -2``."""
    from sympy_extras.core.logic import true
    from sympy_extras.core.relational import ge
    from sympy_extras.functions.elementary.piecewise import piecewise
    if n.is_nonnegative is True and n0 <= 0:
        return solution
    lowest = n0
    for v in range(n0 - 1, n0 - 1 - _BELOW, -1):
        if n.is_nonnegative is True and v < 0:
            return solution
        direct = _direct_sum(F.subs(n, Integer(v)), k, lo, hi.subs(n, Integer(v)))
        if isinstance(direct, Sum):
            break
        if direct.has(NaN, ComplexInfinity):
            # (no sum there: any value will do)
            continue
        at = solution.subs(n, Integer(v))
        if at.has(NaN, ComplexInfinity) or simplify(direct - at) != ZERO:
            break
        lowest = v
    else:
        return solution
    return piecewise((solution, ge(n, Integer(lowest))), (Sum(F, (k, lo, hi)), true))


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("an expression is expected, not %s" % (b,))
    return b


def _ops(e: Expr) -> int:
    count = count_ops(e)
    return count.p if isinstance(count, Integer) else 0


def _nicer(solution: Expr, n: Symbol) -> Expr:
    """The closed form simplified, the gamma functions of half-integer
    arguments removed with the duplication formula and factorials or
    binomials preferred when smaller."""

    def duplicate(e: Expr) -> Expr:
        def is_gamma(g: Basic) -> bool:
            return isinstance(g, Gamma)

        def rule(g: Basic) -> Basic:
            z = g.args[0]
            if not isinstance(z, Expr):
                return g
            half = z - HALF
            if half.is_integer is True or (half.is_polynomial(n) is True and _constant_term(half, n).is_integer is True
                                           and half.is_integer is not False):
                return gamma(2*half)*sqrt(pi)*2**(1 - 2*half)/gamma(half)
            return g
        return _expr(e.replace(is_gamma, rule))

    def triplicate(e: Expr) -> Expr:
        # gamma(z + 1/3) gamma(z + 2/3) = 2 pi 3**(1/2 - 3z) gamma(3z)/gamma(z)
        gammas = [g for g in e.atoms(Gamma) if isinstance(g, Gamma)]
        for g in gammas:
            a = g.args[0]
            for h in gammas:
                b = h.args[0]
                if not isinstance(a, Expr) or not isinstance(b, Expr):
                    continue
                if b - a == THIRD and (a - THIRD).is_polynomial(n) is True:
                    z = a - THIRD
                    formula = 2*pi*3**(HALF - 3*z)*gamma(3*z)/(gamma(z)*h)
                    replacement: dict[Basic, Basic] = {g: formula}
                    return e.xreplace(replacement)
        return e

    candidates = [simplify(combsimp(solution, generic=True))]
    candidates.append(combsimp(duplicate(candidates[0]), generic=True))
    candidates.append(combsimp(triplicate(candidates[-1]), generic=True))
    candidates.append(combsimp(candidates[-1].rewrite(Factorial), generic=True))
    candidates.append(candidates[-1].rewrite(Binomial))
    candidates.append(simplify(candidates[-1]))
    return min(candidates, key=lambda e: (_ops(e), len(str(e))))


def _constant_term(e: Expr, n: Symbol) -> Expr:
    """The term of degree zero of the polynomial ``e`` in ``n``."""
    try:
        return _UPoly.of(e, n).nth(0)
    except ValueError:
        return e


def _start(leading: Expr, n: Symbol) -> int:
    """The first nonnegative integer from which the leading coefficient
    has no more integer zeros."""
    if leading.is_polynomial(n) is not True or not leading.has(n):
        return 0
    start = 0
    for f, _ in factor_list(leading, n)[1]:
        try:
            linear = _UPoly.of(f, n)
        except ValueError:
            continue
        if linear.degree() != 1:
            continue
        root = cancel(-linear.nth(0)/linear.lc())
        if isinstance(root, Integer) and root.p >= start:
            start = root.p + 1
    return start


#: the values of ``n`` at which the right-hand side of :func:`_natural_boundaries` is compared with the sums
_NATURAL_CHECKS: Final = 6


def _natural_boundaries(F: Expr, G: Expr, Z: Telescoper, k: Symbol, lo: Expr, hi: Expr, n: Symbol
                        ) -> Optional[tuple[Expr, int]]:
    """The right-hand side of the recurrence of ``Z`` for the sum of ``F``
    from ``lo`` to ``hi(n)``, with the telescoping identity summed over the
    range of ``S(n)`` itself, ``lo <= k <= hi(n)``, and the terms of ``S(n
    + j)`` beyond ``hi(n)`` added:

    ``sum_j a_j S(n + j) = G(n, hi(n) + 1) - G(n, lo) + sum_j a_j sum_{k=hi(n)+1}^{hi(n+j)} F(n + j, k)``

    (the natural boundaries of a term which vanishes in the range beyond
    its support, ``binomial(n - k, k)`` for ``k > n/2``, rather than the
    values beyond the range, which the gamma form of ``G`` gives as limits
    in ``k``, not as the binomials of negative integers). The values are
    taken at ``n = m + n1``, ``m >= 0``, from the first ``n1 >= 0`` at which
    they are written without a pole (the reciprocal of a gamma function at
    a nonpositive integer is 0), and the right-hand side is compared with
    the sums themselves at ``n = n1, ..., n1 + 5``. ``(rhs, n1)``, the
    recurrence holding for ``n >= n1``; ``None`` when no such ``n1 <= J +
    1`` is found (known bugs, batch 31)."""
    J = Z.order
    extra: list[int] = []
    for j in range(J + 1):
        count = simplify(hi.subs(n, n + j) - hi)
        if not (isinstance(count, Integer) and count.p >= 0):
            return None
        extra.append(count.p)
    m = Dummy('m', integer=True, nonnegative=True)
    for least in range(J + 2):
        at = m + least
        top = hi.subs(n, at)
        try:
            Gm = G.subs(n, at)
            rhs = _natural_value(_value(Gm, k, top + 1)) - _natural_value(_value(Gm, k, lo))
            for j, a in enumerate(Z.coefficients):
                Fj = F.subs(n, at + j)
                for i in range(1, extra[j] + 1):
                    rhs = rhs + a.subs(n, at)*_natural_value(term_at(Fj, k, top + i))
            rhs = simplify(rhs)
        except _Failures:
            continue
        if rhs.has(NaN, ComplexInfinity) or rhs.has(Gamma, Factorial):
            continue
        back = rhs.subs(m, n - least)
        if _natural_rhs_holds(F, k, lo, hi, n, Z, back, least):
            return back, least
    return None


def _natural_value(e: Expr) -> Expr:
    """``e`` with the gamma functions at the nonpositive integers and the
    factorials at the negative integers written ``zoo`` (so that their
    reciprocals vanish)."""
    def at_pole(node: Basic) -> bool:
        if isinstance(node, Gamma):
            z = node.args[0]
            return isinstance(z, Expr) and z.is_integer is True and z.is_nonpositive is True
        if isinstance(node, Factorial):
            z = node.args[0]
            return isinstance(z, Expr) and z.is_integer is True and z.is_negative is True
        return False

    def pole(node: Basic) -> Basic:
        return ComplexInfinity()
    return _expr(e.replace(at_pole, pole))


def _natural_rhs_holds(F: Expr, k: Symbol, lo: Expr, hi: Expr, n: Symbol, Z: Telescoper, rhs: Expr,
                       least: int) -> bool:
    """Whether ``sum_j a_j(v) S(v + j) = rhs(v)`` at ``v = least, ...,
    least + 5``, the sums ``S`` computed term by term."""
    for v in range(least, least + _NATURAL_CHECKS):
        total: Expr = ZERO
        for j, a in enumerate(Z.coefficients):
            direct = _direct_sum(F.subs(n, Integer(v + j)), k, lo, hi.subs(n, Integer(v + j)))
            if isinstance(direct, Sum) or direct.has(NaN, ComplexInfinity):
                return False
            total = total + a.subs(n, Integer(v))*direct
        if simplify(total - rhs.subs(n, Integer(v))) != ZERO:
            return False
    return True


def _fibonacci_solution(coefficients: list[Expr], values: list[Expr], n: Symbol, n0: int) -> Optional[Expr]:
    """The solution of ``a*(S(n + 2) - S(n + 1) - S(n)) = 0`` with
    ``S(n0)``, ``S(n0 + 1)`` given, in Fibonacci numbers: ``c*fibonacci(n +
    t)`` or ``c*lucas(n + t)`` (``|t| <= 3``) when the first values are
    proportional to those of one of them (for every solution ``X`` of the
    recurrence, ``X(m + s) = X(s - 1)*fibonacci(m) + X(s)*fibonacci(m +
    1)`` at every integer ``m``), else ``A*fibonacci(n - n0) +
    B*fibonacci(n - n0 + 1)``; ``None`` for another recurrence."""
    from sympy_extras.functions.combinatorial.numbers import fibonacci, lucas
    a0, a1, a2 = coefficients
    if a2.has(n) or a2 == ZERO or cancel(a0/a2) != -1 or cancel(a1/a2) != -1:
        return None
    s0, s1 = values
    A, B = cancel(s1 - s0), s0
    for offset in (0, 1, -1, 2, -2, 3, -3):
        # (X(n + offset) = X(m + s) for m = n - n0, s = n0 + offset)
        shift = n0 + offset
        for function in (fibonacci, lucas):
            before, here = function(Integer(shift - 1)), function(Integer(shift))
            if cancel(A*here - B*before) != ZERO:
                continue
            c = cancel(B/here) if here != ZERO else cancel(A/before)
            return c*function(n + offset)
    return A*fibonacci(n - n0) + B*fibonacci(n - n0 + 1)


def _value(G: Expr, k: Symbol, at: Expr) -> Expr:
    """``G`` at ``k = at``, by a limit when the substitution is not
    defined."""
    value = G.subs(k, at)
    if value.has(NaN, ComplexInfinity):
        value = limit(G, k, at)
    return simplify(value)


def _Recurrence(recurrence: Expr) -> Optional[Basic]:
    """The recurrence as an unevaluated equation, or ``None`` when it is
    not one (the core's ``Eq`` does not evaluate: a recurrence reducing
    to a nonzero constant must not become the Boolean ``False`` and be
    returned as the sum, and one that is ``nan`` says nothing,
    sympy-extras#33)."""
    if recurrence.has(NaN, ComplexInfinity):
        return None
    return Eq(recurrence, ZERO)


#: the share of the time limit of the settings which :func:`creative_telescoping_sum` takes (``Sum.doit`` tries
#: it last, on every hypergeometric sum which nothing else evaluated)
_TELESCOPING_SHARE: Final = 0.1

#: the values of the variable of the recurrence at which a closed form of
#: :func:`creative_telescoping_sum` is compared with the sum of the terms
_CHECKED_VALUES: Final = range(0, 11)

#: the values of the other parameters at the points of that comparison:
#: rationals, and integers (with their signs) for the integer symbols
_POINT_RATIONALS: Final[tuple[tuple[Rational, ...], ...]] = (
    (Rational(2, 7), Rational(-5, 11), Rational(13, 3), Rational(-7, 13), Rational(11, 17)),
    (Rational(-3, 19), Rational(23, 9), Rational(7, 31), Rational(-29, 11), Rational(37, 13)),
    (Rational(43, 7), Rational(5, 13), Rational(-5, 47), Rational(53, 11), Rational(3, 61)))
_POINT_INTEGERS: Final[tuple[tuple[int, ...], ...]] = (
    (3, 5, 2, -2, 4, 0, -3), (5, 2, 4, -3, 6, 1, -4), (4, 6, 3, -5, 2, 0, -1))


#: the functions a summand of :func:`creative_telescoping_sum` may have (with powers and rational functions): those
#: whose isolated values ``eval_sum`` turns into cases (``exp(l*k)`` has the values ``l = 2*pi*I*j`` too, where
#: the case ``Eq(l, 0)`` found for the closed form misses them)
_TELESCOPED_FUNCTIONS: Final = (Binomial, Factorial, FallingFactorial, RisingFactorial, Gamma)


class _Telescoping:
    """Whether :func:`creative_telescoping_sum` is running: the sums it
    evaluates on its way (initial values, sums at points) do not start it
    again."""
    active: bool = False


def _admissible(s: Symbol, v: Rational) -> bool:
    """Whether the number ``v`` satisfies the assumptions of ``s`` which
    the points of the check may meet (integer, sign, parity)."""
    whole, numerator = isinstance(v, Integer), v.p
    facts = ((s.is_integer, whole), (s.is_positive, numerator > 0), (s.is_negative, numerator < 0),
             (s.is_nonnegative, numerator >= 0), (s.is_nonpositive, numerator <= 0), (s.is_zero, numerator == 0),
             (s.is_even, whole and numerator % 2 == 0), (s.is_odd, whole and numerator % 2 == 1))
    return all(holds == wanted for wanted, holds in facts if wanted is not None)


def _check_points(parameters: Sequence[Symbol]) -> list[dict[Basic, Basic]]:
    """Points of the ``parameters`` which satisfy their assumptions (none
    when one of them has no value among the candidates)."""
    points: list[dict[Basic, Basic]] = []
    for rationals, integers in zip(_POINT_RATIONALS, _POINT_INTEGERS):
        point: dict[Basic, Basic] = {}
        for index, s in enumerate(parameters):
            candidates: list[Rational] = [Integer(v) for v in integers[index:] + integers[:index]] \
                if s.is_integer else [*rationals[index % len(rationals):], *rationals[:index % len(rationals)],
                                      *[Integer(v) for v in integers]]
            value = next((v for v in candidates if _admissible(s, v)), None)
            if value is None:
                return []
            point[s] = value
        points.append(point)
    return points


def _agrees(closed: Expr, direct: Expr) -> bool:
    """Whether two values of a sum at a point are equal: exactly, else to
    30 digits (gamma functions at half-integers and other constants which
    the exact difference keeps)."""
    difference = expand(closed - direct)
    if difference == ZERO:
        return True
    value = reliable_complex(difference, 30)
    size = reliable_complex(direct, 30)
    return value is not None and size is not None and abs(value) <= 1e-25*(1 + abs(size))


def _closed_form_checked(f: Expr, i: Symbol, a: Integer, b: Expr, n: Symbol, value: Expr) -> bool:
    """Whether ``value`` is the sum of the terms of ``f`` from ``a`` to
    ``b`` at ``n = 0, ..., 10``, at two points of the other parameters
    where both sides are defined (of three tried)."""
    parameters = sorted((s for s in (f.free_symbols | value.free_symbols) - {i, n} if isinstance(s, Symbol)),
                        key=lambda s: s.name)
    compared = 0
    for point in _check_points(parameters):
        f_at, value_at = value_at_point(f, point), value_at_point(value, point)
        defined = True
        for v in _CHECKED_VALUES:
            at: dict[Basic, Basic] = {n: Integer(v)}
            top = value_at_point(b, at)
            if not isinstance(top, Integer):
                return False
            # (Karr's convention below the range: minus the terms between)
            sign, span = (1, range(a.p, top.p + 1)) if top.p >= a.p - 1 else (-1, range(top.p + 1, a.p))
            terms = [term_at(value_at_point(f_at, at), i, Integer(j)) for j in span]
            closed = value_at_point(value_at, at)
            if any(t.has(NaN, ComplexInfinity) for t in terms) or closed.has(NaN, ComplexInfinity):
                # (a pole at the point: another one)
                defined = False
                break
            if not _agrees(closed, sign*add(*terms)):
                return False
        if defined:
            compared += 1
            if compared == 2:
                return True
    return False


def creative_telescoping_sum(f: Expr, i: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """The sum of ``f`` from ``a`` to ``b`` by creative telescoping (the
    method of :mod:`~sympy_extras.concrete._sum_methods`, tried last): the
    closed form which :func:`zeilberger_sum` finds through a recurrence of
    order at most 2 in the symbol ``n`` of ``b = s*n + c`` (``s >= 1``,
    ``c`` and ``a`` integers), within a tenth of the time limit of the
    settings; ``None`` when the summand is not hypergeometric in ``i`` and
    ``n``, there is no such recurrence, or its solution is no closed form.
    The summand is a product of powers, rational functions, factorials,
    binomials, rising and falling factorials and gamma functions: the cases
    of the isolated values of the parameters which ``eval_sum`` adds are
    those of the zeros of polynomials (not ``exp(l) = 1`` at ``l =
    2*pi*I*j``).

    The closed form is computed for ``n >= 0``, its condition when ``n``
    may be negative (the sum unevaluated below, where ``eval_sum`` extends
    it as far as Karr's sums agree), and compared with the sum of the terms
    (Karr's sums for an empty range) at ``n = 0, ..., 10``, at two points of the other
    parameters (rationals, integers within their signs for the integer
    symbols); a value not compared so is refused. The cases of the
    parameters are added by ``eval_sum``, as for the other methods.

    Known bugs, batch 30: ``Sum.doit`` did not try creative telescoping,
    and ``Sum(rf(a, k)*rf(b, n - k)*binomial(n, k), (k, 0, n))`` stayed
    unevaluated.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import binomial, rf
    >>> from sympy_extras.concrete.zeilberger import creative_telescoping_sum
    >>> a, b = symbols('a b')
    >>> k = symbols('k', integer=True)
    >>> n = symbols('n', integer=True, nonnegative=True)
    >>> creative_telescoping_sum(rf(a, k)*rf(b, n - k)*binomial(n, k), k, Integer(0), n)
    RisingFactorial(a + b, n)
    """
    if _Telescoping.active or not isinstance(a, Integer) or b.has(Infinity) or f.has(Sum, Product):
        return None
    if any(not isinstance(g, _TELESCOPED_FUNCTIONS) for g in f.atoms(DefinedFunction)):
        return None
    symbols = [s for s in b.free_symbols if isinstance(s, Symbol)]
    if len(symbols) != 1 or symbols[0].is_integer is False:
        return None
    n = symbols[0]
    slope = diff(b, n)
    if not isinstance(slope, Integer) or slope.p < 1 or not isinstance(expand(b - slope*n), Integer):
        return None
    if slope.p == 1 and not f.has(n):
        # an indefinite sum: the recurrence is S(n + 1) - S(n) = f(n + c + 1), whose hypergeometric solutions are
        # those of Gosper's algorithm, which eval_sum has tried (known bugs, batch 31: the sum of
        # 2**k*k*factorial(k + 2) solved that recurrence again in rsolve_linear, whose closed form tries the sum,
        # and the solution of a recurrence at a = -1 ran out of the time of its cases)
        return None
    m = Dummy('n', integer=True, nonnegative=True)
    term, top = f.xreplace({n: m}), b.xreplace({n: m})

    def compute() -> Optional[Basic]:
        _Telescoping.active = True
        try:
            return zeilberger_sum(term, (i, a, top), m, max_order=2, special_values=False)
        except _Failures:
            return None
        finally:
            _Telescoping.active = False
    budget = None if settings.timeout is None else settings.timeout*_TELESCOPING_SHARE
    found = attempt(compute, budget, native=True)
    if not isinstance(found, Expr) or found.has(Sum, Product, AppliedUndef, NaN, ComplexInfinity):
        return None
    if not _closed_form_checked(term, i, a, top, m, found):
        return None
    back: dict[Basic, Basic] = {m: n}
    value = found.xreplace(back)
    if n.is_nonnegative is True:
        return value
    # (the sums below n = 0 are left to Karr's convention: the closed form of the sum of rf(a, k)*rf(b, 2*n -
    # k)*binomial(2*n, k), rf(a + b, 2*n), is not 0 at n = -1)
    return piecewise((value, ge(n, ZERO)), (Sum(f, (i, a, b)), true))
