"""``RootSum``: the sum of a function over the roots of a polynomial, on
the typed core.

Ported from SymPy's ``sympy.polys.rootoftools`` (``RootSum``): the node
:class:`RootSum` holds the polynomial (an expression in its bound
variable), the function (a :class:`~sympy_extras.core.function.Lambda`)
and the variable, and never evaluates; the function :func:`root_sum`
evaluates as SymPy's constructor does. The polynomial is preprocessed
(``preprocess_roots``: denominators and content cleared, a common power
of a parameter or an integer basis scaled out of the roots), the terms of
the function free of the variable are taken out, and the polynomial is
factored: the sum over the roots of a linear factor (of a quadratic one
with ``quadratic=True``) is written with the roots, a factor of higher
degree gives a ``RootSum``, and a function rational in the variable gives
a rational function of the coefficients (the trace of the function in
``K[t]/(q)``, by Newton's sums, where SymPy uses ``symmetrize`` and
``viete``).

``RootSum.doit`` writes the sum with the roots (``roots``) when they are
all found, the derivative is a ``RootSum`` of the derivative, and a
``RootSum`` without free symbols has a numerical value (the roots by
``mpmath.polyroots``). Coefficients which are not polynomials over ``ZZ``
or ``QQ`` in parameters (``sqrt(2)``) are taken as elements of ``EX``: the
polynomial is not factored, as in SymPy.

Examples
========

>>> from sympy_extras.core import symbols, Lambda
>>> from sympy_extras.functions import log
>>> from sympy_extras.polys.rootoftools import RootSum, root_sum
>>> t, x = symbols('t x')
>>> r = root_sum(t**3 - t - 1, Lambda(t, t*log(x + t)), t)
>>> r
RootSum(t**3 - t - 1, Lambda(t, t*log(t + x)))
>>> r.diff(x)
-(2*x - 3)/(x**3 - x + 1)
>>> root_sum(t**3 - 1, Lambda(t, t*log(x + t)), t, quadratic=True)
log(x + 1) + (-1/2 - sqrt(3)*I/2)*log(x - 1/2 - sqrt(3)*I/2) + (-1/2 + sqrt(3)*I/2)*log(x - 1/2 + sqrt(3)*I/2)
>>> root_sum(t**3 - t - 1, Lambda(t, 1/(x + t)), t)
(3*x**2 - 1)/(x**3 - x + 1)
>>> RootSum(t**2 - 2, Lambda(t, t**2), t).doit()
4
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/polys/rootoftools.py (RootSum, _pure_factors) (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: an unevaluating node RootSum and the evaluating function
# root_sum; the rational case by the trace in K[t]/(q) instead of
# symmetrize and viete; the derivative of a function constant in the
# variable is the degree times it (SymPy returns the function itself).
# ---------------------------------------------------------------------
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from fractions import Fraction
from typing import Final, Optional, TypeVar

import mpmath

from sympy_extras.core._precision import working_precision

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic, NodePrinter, ReplacementRule
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import Lambda
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Float, I, Integer, number_from_fraction
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Symbol

from .densearith import dup_mul, dup_rem
from .densebasic import dup_degree, dup_strip
from .densetools import dup_diff
from .domains.domain import Domain
from .domains.expressiondomain import EX, ex_normal
from .euclidtools import dup_invert
from .polyerrors import BasePolynomialError
from .polytools import Poly, cancel, factor, gcd
from .rings import PolyElement

__all__ = ['RootSum', 'root_sum']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

E = TypeVar('E')

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)


def polynomial_coefficients(f: Expr, t: Symbol) -> list[Expr]:
    """The coefficients of the polynomial ``f`` in ``t``, highest degree
    first (SymPy's ``Poly(f, t).all_coeffs()`` over any domain: the
    expanded terms grouped by their power of ``t``); ``ValueError`` when
    ``f`` is no polynomial in ``t``."""
    from .polytools import _decompose_with_gens
    from .polyerrors import PolynomialError
    try:
        decomposed = _decompose_with_gens(f, (t,))
    except PolynomialError as error:
        raise ValueError(str(error))
    terms: dict[int, Expr] = {}
    for monomial, parts in decomposed.items():
        value = add(*parts)
        if value != _ZERO:
            terms[monomial[0]] = value
    if not terms:
        return []
    n = max(terms)
    return [terms.get(k, _ZERO) for k in range(n, -1, -1)]


def expr_of_coefficients(coefficients: list[Expr], t: Expr) -> Expr:
    """``sum c_k t**k`` (SymPy's ``Poly.as_expr``) of coefficients given
    highest degree first."""
    n = len(coefficients) - 1
    terms: list[Expr] = []
    for i, c in enumerate(coefficients):
        if c == _ZERO:
            continue
        k = n - i
        terms.append(mul(c, pow(t, Integer(k))) if k else c)
    return add(*terms) if terms else _ZERO


def _xreplace(e: Expr, rule: ReplacementRule) -> Expr:
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _call(fun: Lambda, value: Expr) -> Expr:
    """SymPy's ``Lambda.__call__``: the body with the variable replaced
    (``xreplace``)."""
    return _xreplace(fun.expr, {fun.variables[0]: value})


def _is_radical_number(e: Basic) -> bool:
    """A number which SymPy's ``construct_domain`` takes as algebraic (the
    domain ``EX``): a radical of a number, ``I``."""
    from sympy_extras.core.numbers import ImaginaryUnit, Rational
    if isinstance(e, ImaginaryUnit):
        return True
    return isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.q != 1 and not e.base.free_symbols


def has_radical_number(e: Expr) -> bool:
    """Whether ``e`` has a radical of a number or ``I``."""
    from sympy_extras.core.basic import preorder_traversal
    return any(_is_radical_number(node) for node in preorder_traversal(e))


def generic_constants(e: Expr, radicals: bool = False) -> tuple[Expr, dict[Basic, Basic]]:
    """``e`` with its constants which are not rational numbers (``pi``,
    ``tan(1)``, ``exp(2)``; with ``radicals`` also ``sqrt(2)`` and ``I``)
    replaced by dummies, as SymPy's ``construct_domain`` takes the
    transcendental ones as generators of a polynomial domain, and the map
    back."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.symbol import Dummy
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}

    def walk(node: Expr) -> None:
        if isinstance(node, Rational) or node.free_symbols and not node.args:
            return
        if not node.free_symbols and not isinstance(node, (Add, Mul)) and \
                (radicals or not has_radical_number(node)) and \
                not (isinstance(node, Pow) and isinstance(node.exp, Rational) and node.exp.q == 1):
            if node not in forward:
                d = Dummy('c%d' % len(forward))
                forward[node] = d
                back[d] = node
            return
        for a in node.args:
            if isinstance(a, Expr):
                walk(a)

    walk(e)
    if not forward:
        return e, back
    return _xreplace(e, forward), back


class _Polynomial:
    """The polynomial of a ``RootSum`` after ``preprocess_roots``: a
    native ``Poly`` over ``ZZ``, ``QQ`` or ``ZZ[params]`` (the
    transcendental constants of the coefficients replaced by dummies,
    ``back`` restores them), or the coefficients over ``EX`` (``poly`` is
    ``None``). ``coefficients`` are the restored ones."""

    def __init__(self, poly: Optional[Poly], coefficients: list[Expr], t: Symbol,
                 back: Optional[dict[Basic, Basic]] = None) -> None:
        self.poly: Final[Optional[Poly]] = poly
        self.back: Final[dict[Basic, Basic]] = back if back is not None else {}
        self.coefficients: Final[list[Expr]] = [self.restored(c) for c in coefficients]
        self.t: Final[Symbol] = t

    def restored(self, e: Expr) -> Expr:
        return _xreplace(e, self.back) if self.back else e

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    def as_expr(self) -> Expr:
        if self.poly is not None:
            return self.restored(self.poly.as_expr())
        return expr_of_coefficients(self.coefficients, self.t)


def _transformed(f: Expr, t: Symbol) -> tuple[Expr, _Polynomial]:
    """SymPy's ``RootSum._transform``: ``(coeff, poly)``, the roots of
    ``f`` being ``coeff`` times those of ``poly`` (``preprocess_roots``);
    over ``EX`` (radicals of numbers) the denominators cleared only."""
    from .polyroots import preprocess_roots
    if len(polynomial_coefficients(f, t)) < 1:
        raise ValueError('the zero polynomial has no roots to sum over')
    numerator, _ = cancel(f, t).as_numer_denom()
    if has_radical_number(numerator):
        return _ONE, _Polynomial(None, polynomial_coefficients(numerator, t), t)
    generic, back = generic_constants(numerator)
    try:
        native = Poly(generic, t)
    except _FAILURES:
        return _ONE, _Polynomial(None, polynomial_coefficients(numerator, t), t)
    if native.gens != (t,) or native.is_ex:
        # (over EX: the polynomial as SymPy keeps it, its roots not scaled)
        return _ONE, _Polynomial(None, polynomial_coefficients(numerator, t), t)
    coeff, poly = preprocess_roots(native)
    p = _Polynomial(poly, [c for c in poly.all_coeffs()], t, back)
    return p.restored(coeff), p


def _pure_factors(p: _Polynomial) -> list[tuple[_Polynomial, int]]:
    """SymPy's ``_pure_factors``: the irreducible factors over the domain
    (the polynomial itself over ``EX``, which SymPy does not factor)."""
    if p.poly is None:
        return [(p, 1)]
    _, factors = p.poly.factor_list()
    return [(_Polynomial(g, list(g.all_coeffs()), p.t, p.back), k) for g, k in factors]


def _simplified(e: Expr) -> Expr:
    """SymPy's ``simplify`` of a root over ``EX`` (within the time limit)."""
    from sympy_extras._timeout import attempt
    from sympy_extras.settings import settings
    from sympy_extras.simplify.simplify import simplify
    limit = settings.timeout
    found = attempt(lambda: simplify(e), None if limit is None else limit/10, native=True)
    return e if found is None else found


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_linear (the domain EX)
def _linear_root(p: _Polynomial) -> Expr:
    from .polyroots import roots_linear
    if p.poly is not None:
        return p.restored(roots_linear(p.poly)[0])
    b, c = p.coefficients
    return _simplified(mul(Integer(-1), c, pow(b, Integer(-1))))


# PORTED FROM SYMPY: sympy/polys/polyroots.py:roots_quadratic (the domain EX)
def _quadratic_roots(p: _Polynomial) -> list[Expr]:
    from .polyroots import _sqrt, roots_quadratic
    from sympy_extras.core.exprtools import factor_terms
    if p.poly is not None:
        return [p.restored(r) for r in roots_quadratic(p.poly)]
    a, b, c = p.coefficients
    if c == _ZERO:
        return [_ZERO, _simplified(mul(Integer(-1), b, pow(a, Integer(-1))))]
    if b == _ZERO:
        R = _sqrt(_simplified(mul(Integer(-1), c, pow(a, Integer(-1)))))
        return [mul(Integer(-1), R), R]
    d = _simplified(add(pow(b, Integer(2)), mul(Integer(-4), a, c)))
    A = mul(Integer(2), a)
    B = _simplified(mul(Integer(-1), b, pow(A, Integer(-1))))
    D = factor_terms(mul(_sqrt(d), pow(A, Integer(-1))))
    r0, r1 = add(B, mul(Integer(-1), D)), add(B, D)
    if a.is_negative is True:
        r0, r1 = r1, r0
    else:
        from .polyroots import _expand_2arg
        r0, r1 = _expand_2arg(r0), _expand_2arg(r1)
    return [r0, r1]


def _linear_denominator_case(p: _Polynomial, fun: Lambda) -> Optional[Expr]:
    """The sum of ``g(r)/(a + b*r)`` over the roots ``r`` of ``p``, ``a``
    and ``b`` with symbols which ``g``, a rational function, and ``p`` do
    not have: ``g`` is reduced to a polynomial ``S`` modulo ``p``, and
    ``sum S(r)/(y - r) = (S*p' mod p)(y)/p(y)`` (both sides are proper
    with the same residues) at ``y = -a/b``. The derivative of ``sum
    g(r)*log(x - r)`` is of this form; the inverse of ``x - r`` modulo
    ``p`` has powers of ``p(x)`` in its denominators, and took minutes
    with ``sqrt(2)`` in the coefficients. ``None`` for another function."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    var = fun.variables[0]
    symbols: set[Symbol] = set()
    for c in p.coefficients:
        symbols |= c.free_symbols
    line: Optional[tuple[Expr, Expr]] = None
    rest: list[Expr] = []
    for part in Mul.make_args(fun.expr):
        if part.free_symbols <= {var}:
            rest.append(part)
            continue
        if line is not None or not isinstance(part, Pow) or part.exp != Integer(-1):
            return None
        b = part.base.diff(var)
        a = as_expr(part.base.subs(var, _ZERO))
        if b.has(var) or b == _ZERO or a.has(var) \
                or add(part.base, mul(Integer(-1), a), mul(Integer(-1), b, var)).expand() != _ZERO:
            return None
        line = a, b
    if line is None or symbols & (line[0].free_symbols | line[1].free_symbols):
        return None
    numerator, denominator = mul(*rest).as_numer_denom()
    try:
        N = [EX.from_expr(c) for c in polynomial_coefficients(numerator, var)]
        D = [EX.from_expr(c) for c in polynomial_coefficients(denominator, var)]
        q = dup_strip([EX.from_expr(c) for c in p.coefficients], EX)
        derivative = dup_diff(q, 1, EX)
        if dup_strip(D, EX) == derivative:
            # (g = N/p': the sum is that of Lagrange's interpolation)
            over = dup_rem(N, q, EX)
        else:
            inverse = dup_invert(dup_rem(D, q, EX), q, EX)
            over = dup_rem(dup_mul(dup_rem(dup_mul(N, inverse, EX), q, EX), derivative, EX), q, EX)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError):
        return None
    a, b = line
    y = mul(Integer(-1), a, pow(b, Integer(-1)))
    value = mul(expr_of_coefficients(over, y), pow(expr_of_coefficients(q, y), Integer(-1)))
    return mul(Integer(-1), value, pow(b, Integer(-1)))


def _generic_form(e: Expr, var: Symbol) -> Optional[tuple[Expr, dict[Basic, Basic], list[str]]]:
    """``e``, a rational function of ``var``, with its symbols and its
    subexpressions free of ``var`` which are not rational operations on
    symbols (``sqrt(x**2 + 1)``, ``exp(x)``) replaced by new symbols with
    names of their own, so that it is a rational function over the
    rationals of the new symbols; the map back and the names (``var``
    first). ``None`` when ``e`` has a number which is not rational
    (``sqrt(2)``, ``I``: the ``EX`` path) or ``var`` inside such a
    subexpression."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.symbol import Dummy
    forward: dict[Basic, Basic] = {}
    back: dict[Basic, Basic] = {}
    names: list[str] = []

    def generic(node: Basic) -> Basic:
        if node not in forward:
            symbol = Dummy('g%d' % len(names))
            name = '_rootsum_%d_%d' % (id(symbol), len(names))
            renamed = Symbol(name)
            forward[node] = renamed
            back[renamed] = node
            names.append(name)
        return forward[node]

    generic(var)

    def walk(node: Expr) -> Optional[Expr]:
        if isinstance(node, Rational):
            return node
        if isinstance(node, Symbol):
            return as_expr(generic(node))
        if isinstance(node, (Add, Mul)) or (isinstance(node, Pow) and isinstance(node.exp, Integer)):
            parts: list[Expr] = []
            for a in node.args:
                if not isinstance(a, Expr):
                    return None
                found = walk(a)
                if found is None:
                    return None
                parts.append(found)
            if isinstance(node, Add):
                return add(*parts)
            if isinstance(node, Mul):
                return mul(*parts)
            return pow(parts[0], parts[1])
        if var in node.free_symbols or not node.free_symbols:
            return None
        return as_expr(generic(node))

    found = walk(e)
    if found is None:
        return None
    return found, back, names


def _bordered_ratio(M: list[list[E]], c: list[E], R: Domain[E]) -> Optional[tuple[E, E]]:
    """``(a, b)`` with ``c M**(-1) e_0 = a/b``: by Bareiss' fraction-free
    elimination of ``[[M, e_0], [c, 0]]``, whose determinant is ``-det(M)
    c M**(-1) e_0`` (the Schur complement), ``b = det(M)`` the leading
    minor reached on the way; ``None`` when ``M`` is singular."""
    d = len(M)
    A: list[list[E]] = [list(M[i]) + [R.one if i == 0 else R.zero] for i in range(d)]
    A.append(list(c) + [R.zero])
    previous = R.one
    sign = 1
    for k in range(d):
        if R.is_zero(A[k][k]):
            for i in range(k + 1, d):
                if not R.is_zero(A[i][k]):
                    A[k], A[i] = A[i], A[k]
                    sign = -sign
                    break
            else:
                return None
        pivot = A[k][k]
        for i in range(k + 1, d + 1):
            for j in range(k + 1, d + 1):
                A[i][j] = R.exquo(R.sub(R.mul(A[i][j], pivot), R.mul(A[i][k], A[k][j])), previous)
            A[i][k] = R.zero
        previous = pivot
    # A[d - 1][d - 1] = sign*det(M), A[d][d] = sign*det(bordered)
    return R.neg(A[d][d]), A[d - 1][d - 1]


#: the largest number of terms which the determinant of the typed trace may
#: have (the product over the variables of ``n*d_i + 1``, ``d_i`` the degree
#: of the matrix in the ``i``-th variable): past it, the exact divisions of
#: Bareiss' elimination over the polynomials in pure Python do not end in
#: reasonable time (the derivative of a sum over the roots of a polynomial of
#: degree eight with ``sqrt(x)`` and ``sqrt(1 - sqrt(x))``, about two million
#: terms, ran for hours), and the sum stays a :class:`RootSum`
_TYPED_TRACE_TERMS: Final[int] = 20000

#: the same bound on the degrees read on the tree of the function before its
#: fractions are put together (:func:`_degree_bounds`), which overestimate
#: them
_TYPED_TRACE_ESTIMATE: Final[int] = 10**5


class _TraceTooLarge(Exception):
    """The trace of :func:`_typed_trace` is too large to compute: the sum
    stays a :class:`RootSum` (the ``EX`` path would be slower still)."""


def _degree_bounds(e: Expr, names: Mapping[str, int]) -> Optional[tuple[list[int], list[int]]]:
    """Upper bounds of the degrees in each of the symbols ``names`` (their
    positions) of the numerator and of the denominator of the rational
    function ``e`` once its fractions are put together, read on the tree
    without putting them together (``a/b + c/d`` is ``(a d + c b)/(b
    d)``); ``None`` when ``e`` is not a rational function of them."""
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.numbers import Rational
    size = len(names)
    if isinstance(e, Symbol):
        top = [0]*size
        if e.name in names:
            top[names[e.name]] = 1
        return top, [0]*size
    if isinstance(e, Rational):
        return [0]*size, [0]*size
    if isinstance(e, (Add, Mul)):
        parts: list[tuple[list[int], list[int]]] = []
        for arg in e.args:
            if not isinstance(arg, Expr):
                return None
            found = _degree_bounds(arg, names)
            if found is None:
                return None
            parts.append(found)
        bottom = [sum(part[1][i] for part in parts) for i in range(size)]
        if isinstance(e, Mul):
            return [sum(part[0][i] for part in parts) for i in range(size)], bottom
        return [max(part[0][i] + bottom[i] - part[1][i] for part in parts) for i in range(size)], bottom
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        found = _degree_bounds(e.base, names)
        if found is None:
            return None
        k = int(e.exp)
        top, bottom = (found[0], found[1]) if k >= 0 else (found[1], found[0])
        return [abs(k)*d for d in top], [abs(k)*d for d in bottom]
    return None


def _typed_trace(p: _Polynomial, fun: Lambda) -> Optional[Expr]:
    """The sum of the rational function ``fun`` over the roots of the
    irreducible ``p`` with rational coefficients when the coefficients of
    ``fun`` are rational functions of symbols and of subexpressions free of
    the variable (``sqrt(x**2 + 1)``, taken as new variables): the trace
    of ``N/D`` in ``K[t]/(p)``, ``K`` the field of these variables, is ``c
    M**(-1) e_0`` with ``M`` the matrix of the multiplication by ``D`` in
    the basis ``1, t, ..., t**(n - 1)`` and ``c_k`` the trace of ``N
    t**k`` (Newton's power sums), computed without fractions over the
    polynomials in the variables (Bareiss), where the inverse of ``D``
    modulo ``p`` over ``EX`` took minutes (the derivative of a sum of
    logarithms of algebraic functions of degree six over the roots); the
    variables are put back at the end, and the value is kept only when its
    denominator is proved nonzero at a point (the variables are not
    independent: ``sqrt(x**2 + 1)**2`` is ``x**2 + 1``). ``None`` for
    another sum (the ``EX`` path then); :class:`_TraceTooLarge` when the
    determinant may have more than ``_TYPED_TRACE_TERMS`` terms."""
    from sympy_extras.core.numbers import Rational
    from .domains.sparsepolynomialring import RationalPolynomialRing
    if p.back or any(not isinstance(c, Rational) for c in p.coefficients):
        return None
    var = fun.variables[0]
    generic = _generic_form(fun.expr, var)
    if generic is None:
        return None
    e, back, names = generic
    if all(isinstance(node, Symbol) for node in back.values()):
        # rational functions of symbols: the factored trace of EX
        return None
    t = Symbol(names[0])
    n = p.degree
    bounds = _degree_bounds(e, {name: i for i, name in enumerate(names)})
    if bounds is not None:
        # the size of the determinant before the fractions are put
        # together (which took half a minute on the sum that is too large)
        estimate = 1
        for i in range(1, len(names)):
            estimate *= n*max(bounds[0][i], bounds[1][i]) + 1
        if estimate > _TYPED_TRACE_ESTIMATE:
            raise _TraceTooLarge()
    numerator, denominator = cancel(e).as_numer_denom()
    R = RationalPolynomialRing(names[1:])
    try:
        N = [R.from_expr(c) for c in polynomial_coefficients(numerator, t)]
        D = [R.from_expr(c) for c in polynomial_coefficients(denominator, t)]
    except ValueError:
        return None
    rationals = [Fraction(c.p, c.q) for c in p.coefficients if isinstance(c, Rational)]
    n = len(rationals) - 1
    q = [R.from_expr(Rational(a.numerator, a.denominator)/Rational(rationals[0].numerator, rationals[0].denominator))
         for a in rationals]
    # Newton's power sums p_0, ..., p_(2n - 2) of the monic q
    e_ = [a/rationals[0] for a in rationals]
    sums: list[Fraction] = [Fraction(n)]
    for k in range(1, 2*n - 1):
        total = Fraction(k)*e_[k] if k <= n else Fraction(0)
        for i in range(1, min(k, n + 1)):
            total += e_[i]*sums[k - i]
        sums.append(-total)
    N_ = dup_rem(dup_strip(N, R), q, R)
    D_ = dup_rem(dup_strip(D, R), q, R)
    if not D_:
        return None
    columns: list[list[PolyElement[Fraction]]] = []
    power = D_
    for k in range(n):
        reduced = dup_rem(power, q, R)
        coordinates = [R.zero]*(n - len(reduced)) + list(reduced)
        columns.append(list(reversed(coordinates)))  # low degree first
        power = [*reduced, R.zero]
    M = [[columns[k][i] for k in range(n)] for i in range(n)]
    N_low = list(reversed(N_))
    c: list[PolyElement[Fraction]] = []
    for k in range(n):
        total_ = R.zero
        for i, a in enumerate(N_low):
            if not R.is_zero(a):
                total_ = R.add(total_, R.mul(a, R.from_expr(Rational(sums[i + k].numerator, sums[i + k].denominator))))
        c.append(total_)
    entries = [a for row in [*M, c] for a in row if not R.is_zero(a)]
    bound = 1
    for i in range(len(names) - 1):
        bound *= n*max((a.degree_in(i) for a in entries), default=0) + 1
    if bound > _TYPED_TRACE_TERMS:
        raise _TraceTooLarge()
    found = _bordered_ratio(M, c, R)
    if found is None:
        return None
    top, bottom = R.cancel(found[0], found[1])
    value_bottom = _xreplace(R.to_expr(bottom), back)
    if not _proved_nonzero(value_bottom):
        return None
    return mul(_xreplace(R.to_expr(top), back), pow(value_bottom, Integer(-1)))


def _proved_nonzero(e: Expr) -> bool:
    """Whether ``e`` is proved to be no zero function: a nonzero value at
    one of a few rational points (a value which no rounding error
    decides)."""
    if not e.free_symbols:
        return e != _ZERO
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.numbers import Rational
    symbols = sorted(e.free_symbols, key=lambda s: s.name)
    for k, point in enumerate((Rational(3, 7), Rational(-5, 3), Rational(11, 13), Rational(-2, 9))):
        values: dict[Symbol, Expr] = {s: point + Rational(i, 17 + k) for i, s in enumerate(symbols)}
        value = reliable_complex(e, 15, values)
        if value is not None and abs(value) > 1e-10:
            return True
    return False


def _rational_case(p: _Polynomial, fun: Lambda) -> Optional[Expr]:
    """The sum of the rational function ``fun`` over the roots of the
    irreducible ``p``: the trace of ``N/D`` in ``K[t]/(p)``, ``N/D`` reduced
    to a polynomial ``S`` of degree below ``n = deg p`` (``D`` inverted
    modulo ``p``) and ``sum s_k p_k`` with Newton's power sums ``p_k``;
    factored, as SymPy factors its symmetric reduction. ``None`` when
    ``D`` vanishes at the roots. A polynomial with rational coefficients
    and a function whose coefficients have subexpressions with symbols
    which are not rational (``sqrt(x**2 + 1)``) go through the typed
    trace of :func:`_typed_trace` (not factored); ``None`` too when that
    trace is too large (the sum then stays a :class:`RootSum`)."""
    try:
        typed = _typed_trace(p, fun)
    except _TraceTooLarge:
        return None
    if typed is not None:
        return typed
    if any(_is_radical_number(node) for c in p.coefficients for node in c.atoms(Pow)):
        linear = _linear_denominator_case(p, fun)
        if linear is not None:
            return linear
    var = fun.variables[0]
    n = p.degree
    numerator, denominator = cancel(fun.expr, var).as_numer_denom()
    try:
        N = [EX.from_expr(c) for c in polynomial_coefficients(numerator, var)]
        D = [EX.from_expr(c) for c in polynomial_coefficients(denominator, var)]
    except ValueError:
        return None
    lc = p.coefficients[0]
    q = dup_strip([EX.exquo(c, lc) for c in p.coefficients], EX)
    try:
        inverse = dup_invert(dup_rem(D, q, EX), q, EX)
    except (ValueError, ZeroDivisionError):
        return None
    S = dup_rem(dup_mul(N, inverse, EX), q, EX)
    # Newton's sums of the monic q = t**n + c[1] t**(n-1) + ... + c[n]
    c = q
    sums: list[Expr] = [Integer(n)]
    for k in range(1, n):
        total = mul(Integer(k), c[k])
        for i in range(1, k):
            total = EX.add(total, EX.mul(c[i], sums[k - i]))
        sums.append(EX.neg(total) if total != _ZERO else _ZERO)
    trace: Expr = _ZERO
    m = dup_degree(S)
    for i, s in enumerate(S):
        trace = EX.add(trace, EX.mul(s, sums[m - i]))
    return factor(ex_normal(trace))


def _root_sum(poly: _Polynomial, fun: Lambda, auto: bool) -> Expr:
    """SymPy's ``RootSum.new``: a function free of the variable times the
    degree, the rational case, or the node."""
    var = fun.variables[0]
    if not fun.expr.has(var):
        return mul(Integer(poly.degree), fun.expr)
    if auto and fun.expr.is_rational_function(var) is True:
        value = _rational_case(poly, fun)
        if value is not None:
            return value
    return RootSum(poly.as_expr(), fun, poly.t)


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:RootSum.__new__
def root_sum(f: Expr, fun: Optional[Lambda] = None, t: Optional[Symbol] = None, auto: bool = True,
             quadratic: bool = False) -> Expr:
    """The sum of ``fun`` over the roots of the polynomial ``f`` in ``t``
    (counted with multiplicity), evaluated as SymPy's ``RootSum``
    evaluates: the sums over the linear factors (and the quadratic ones,
    with ``quadratic``) written with the roots, the rational functions of
    the roots written in the coefficients (with ``auto``), the rest as
    :class:`RootSum` nodes of the irreducible factors.

    >>> from sympy_extras.core import symbols, Lambda
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.polys.rootoftools import root_sum
    >>> t, x = symbols('t x')
    >>> root_sum(4*t**3 - 2*t - 2, Lambda(t, t*log(x + t)), t)
    log(x + 1) + RootSum(2*t**2 + 2*t + 1, Lambda(t, t*log(t + x)))
    >>> root_sum(t**3 - t - 1, Lambda(t, 2*t*log(x + t) + 3), t)
    2*RootSum(t**3 - t - 1, Lambda(t, t*log(t + x))) + 9
    """
    if t is None:
        free = sorted(f.free_symbols, key=lambda s: s.sort_key())
        if len(free) != 1:
            raise ValueError("the variable of %s is needed" % (f,))
        t = free[0]
    coeff, poly = _transformed(f, t)
    if fun is None:
        fun = Lambda(t, t)
    var, expr = fun.variables[0], fun.expr
    if coeff != _ONE:
        expr = expr.subs(var, mul(coeff, var))
    deg = poly.degree
    if not expr.has(var):
        return mul(Integer(deg), expr)
    from sympy_extras.core.add import Add
    from sympy_extras.core.mul import Mul
    add_const: Expr = _ZERO
    mul_const: Expr = _ONE
    if isinstance(expr, Add):
        add_const, expr = expr.as_independent(var, as_Add=True)
    if isinstance(expr, Mul):
        mul_const, expr = expr.as_independent(var, as_Add=False)
    func = Lambda(var, expr)
    rational = expr.is_rational_function(var) is True
    terms: list[Expr] = []
    for factor_poly, k in _pure_factors(poly):
        term: Expr
        if factor_poly.degree == 1:
            term = _call(func, _linear_root(factor_poly))
        elif quadratic and factor_poly.degree == 2:
            term = add(_ZERO, *[_call(func, r) for r in _quadratic_roots(factor_poly)])
        else:
            value = _rational_case(factor_poly, func) if rational and auto else None
            term = value if value is not None else RootSum(factor_poly.as_expr(), func, t)
        terms.append(mul(Integer(k), term))
    return add(mul(mul_const, add(*terms)), mul(Integer(deg), add_const))


# PORTED FROM SYMPY: sympy/polys/rootoftools.py:RootSum
class RootSum(Expr):
    """The sum of the function ``fun`` (a :class:`Lambda` of one variable)
    over the roots of the polynomial ``f`` in the bound variable ``t``,
    counted with multiplicity. The constructor checks and stores its
    arguments (:func:`root_sum` evaluates).

    >>> from sympy_extras.core import symbols, Lambda
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.polys.rootoftools import RootSum
    >>> t, x = symbols('t x')
    >>> r = RootSum(t**3 + t + 1, Lambda(t, t*log(x - t)), t)
    >>> r, r.args, r.free_symbols
    (RootSum(t**3 + t + 1, Lambda(t, t*log(-t + x))), (t**3 + t + 1, Lambda(t, t*log(-t + x)), t), {x})
    >>> r.subs(x, 2)
    RootSum(t**3 + t + 1, Lambda(t, t*log(2 - t)))
    >>> r.subs(x, 2).evalf(10)
    1.227313065
    """

    __slots__ = ('_polynomial', '_function', '_variable')

    def __init__(self, f: Expr, fun: Lambda, t: Symbol) -> None:
        if not isinstance(f, Expr):
            raise TypeError("an expression is expected, got %s" % (f,))
        if not isinstance(fun, Lambda) or fun.nargs != 1:
            raise ValueError("expected a univariate function, got %s" % (fun,))
        if not isinstance(t, Symbol):
            raise TypeError("RootSum(f, fun, t) takes the variable t of f")
        self._polynomial: Final[Expr] = f
        self._function: Final[Lambda] = fun
        self._variable: Final[Symbol] = t
        Basic.__init__(self)

    @property
    def args(self) -> tuple[Basic, ...]:
        return (self._polynomial, self._function, self._variable)

    def _eval_facts(self) -> dict[str, bool]:
        # a sum of values of a commutative function, as in SymPy (the
        # printers place a term not known to commute after the others)
        commutative = self._function.expr.is_commutative
        return {} if commutative is None else {'commutative': commutative}

    @property
    def expr(self) -> Expr:
        """The polynomial, in the bound variable."""
        return self._polynomial

    @property
    def fun(self) -> Lambda:
        """The function summed over the roots."""
        return self._function

    @property
    def variable(self) -> Symbol:
        """The variable of the polynomial (bound)."""
        return self._variable

    @property
    def coefficients(self) -> list[Expr]:
        """The coefficients of the polynomial, highest degree first."""
        return polynomial_coefficients(self._polynomial, self._variable)

    @property
    def degree(self) -> int:
        return len(self.coefficients) - 1

    @property
    def free_symbols(self) -> set[Symbol]:
        return (self._polynomial.free_symbols - {self._variable}) | self._function.free_symbols

    @property
    def bound_symbols(self) -> tuple[Symbol, ...]:
        return (self._variable,)

    def _is_number_node(self) -> Optional[bool]:
        return not self.free_symbols

    @staticmethod
    def _checked(args: tuple[Basic, ...]) -> tuple[Expr, Lambda, Symbol]:
        f, fun, t = args
        if not (isinstance(f, Expr) and isinstance(fun, Lambda) and isinstance(t, Symbol)):
            raise TypeError("invalid arguments of a RootSum: %s" % (args,))
        return f, fun, t

    def _rebuild(self, args: tuple[Basic, ...]) -> Basic:
        f, fun, t = self._checked(args)
        return RootSum(f, fun, t)

    def _evaluated(self, args: tuple[Basic, ...]) -> Basic:
        f, fun, t = self._checked(args)
        return root_sum(f, fun, t)

    def _replaced(self, f: Basic, body: Basic, evaluated: bool) -> Basic:
        if f is self._polynomial and body is self._function.expr:
            return self
        if not (isinstance(f, Expr) and isinstance(body, Expr)):
            raise TypeError("the replacement made %s a non-expression" % (self,))
        fun = Lambda(self._function.variables[0], body)
        return root_sum(f, fun, self._variable) if evaluated else RootSum(f, fun, self._variable)

    def substituted_node(self, replace: Callable[[Basic], Basic]) -> Basic:
        """The sum with ``replace`` applied to its polynomial and to its
        function, kept a node, not written in the coefficients as the
        substitution of the class writes it: for the numerical values,
        which take the sum at the numerical roots."""
        return self._replaced(replace(self._polynomial), replace(self._function.expr), False)

    def _scopes(self) -> Iterable[tuple[Basic, frozenset[Symbol]]]:
        # the function binds its own variable
        return [(self._polynomial, frozenset((self._variable,)))]

    def _rename_bound(self, rule: Mapping[Basic, Basic]) -> Basic:
        f, t = self._polynomial._xreplace_evaluated(rule), rule.get(self._variable, self._variable)
        if not (isinstance(f, Expr) and isinstance(t, Symbol)):
            raise TypeError("invalid names %s of the variable of %s" % (rule, self))
        return RootSum(f, self._function, t)

    def _subs(self, old: Basic, new: Basic) -> Basic:
        # the variables are bound: a substitution of them leaves them alone,
        # and they are renamed where new contains them
        if self == old:
            return new
        safe = self._without_capture(old, new)
        fun = self._function._without_capture(old, new)
        if safe is not self or fun is not self._function:
            if not (isinstance(safe, RootSum) and isinstance(fun, Lambda)):
                raise TypeError("the variables of %s cannot be renamed" % (self,))
            return RootSum(safe.expr, fun, safe.variable)._subs(old, new)
        f: Basic = self._polynomial if old == self._variable else self._polynomial._subs(old, new)
        body: Basic = self._function.expr
        if old != self._function.variables[0]:
            body = body._subs(old, new)
        return self._replaced(f, body, True)

    def _xreplace(self, rule: ReplacementRule) -> Basic:
        if self in rule:
            return rule[self]
        return self._replaced(self._polynomial._xreplace(rule), self._function.expr._xreplace(rule), False)

    def _xreplace_evaluated(self, rule: ReplacementRule) -> Basic:
        if self in rule:
            return rule[self]
        return self._replaced(self._polynomial._xreplace_evaluated(rule),
                              self._function.expr._xreplace_evaluated(rule), True)

    def doit(self) -> Expr:
        """The sum written with the roots (``roots``) when they are all
        found, the node otherwise (SymPy's ``RootSum.doit``)."""
        from .polyroots import roots
        try:
            found = roots(self._polynomial, self._variable, multiple=True)
        except _FAILURES:
            return self
        if not isinstance(found, list) or len(found) < self.degree:
            return self
        return add(*[_call(self._function, r) for r in found])

    def _eval_derivative_node(self, s: Symbol) -> Optional[Expr]:
        """The derivative of the sum, the roots moving with ``s`` when the
        polynomial depends on it: at a simple root of ``P(t, s)``, ``r' =
        -P_s(r)/P_t(r)``, so the summand is ``f_s - f_t P_s/P_t`` (SymPy
        differentiates the summand only, sympy/sympy#31179); ``None`` (an
        unevaluated derivative) for a polynomial whose roots are not
        simple for a generic ``s``. The sum of a rational function is
        written in the coefficients unless that is too large (see
        :func:`_typed_trace`): it stays a sum over the roots then."""
        # PORTED FROM SYMPY: sympy/polys/rootoftools.py:RootSum._eval_derivative, with the moving roots
        var = self._function.variables[0]
        summand = self._function.expr
        derivative = as_expr(summand.diff(s))
        t = self._variable
        p_s = as_expr(self._polynomial.diff(s))
        if p_s != 0:
            p_t = as_expr(self._polynomial.diff(t))
            try:
                common = gcd(self._polynomial, p_t, t)
            except BasePolynomialError:
                return None
            if common.has(t):
                return None
            moving = as_expr(cancel(p_s/p_t)).xreplace({t: var})
            derivative = derivative - as_expr(summand.diff(var))*as_expr(moving)
        fun = Lambda(var, derivative)
        poly = _Polynomial(None, self.coefficients, self._variable)
        return _root_sum(poly, fun, True)

    def _numeric_node(self, prec: int) -> Optional[mpmath.mpc]:
        """The sum of the function at the numerical roots."""
        if self.free_symbols:
            return None
        from sympy_extras.core.evalf import mpf_to_fraction, numeric_value
        working = prec + 30
        values: list[mpmath.mpc] = []
        for c in self.coefficients:
            value = numeric_value(c, working)
            if value is None:
                return None
            values.append(value)
        if len(values) < 2:
            return mpmath.mpc(0)
        with working_precision(working):
            try:
                found = mpmath.polyroots(values, maxsteps=500, extraprec=2*working)
            except (mpmath.libmp.libhyper.NoConvergence, ValueError, ZeroDivisionError):
                return None
            total = mpmath.mpc(0)
            for r in found:
                z = mpmath.mpc(r)
                re = Float(number_from_fraction(mpf_to_fraction(mpmath.mpf(z.real))), precision=working)
                im = Float(number_from_fraction(mpf_to_fraction(mpmath.mpf(z.imag))), precision=working)
                value_at = numeric_value(_call(self._function, add(re, mul(im, I))), working)
                if value_at is None:
                    return None
                total += value_at
            return total

    def _sympystr(self, printer: NodePrinter) -> str:
        return 'RootSum(%s, %s)' % (printer.doprint(self._polynomial), printer.doprint(self._function))
