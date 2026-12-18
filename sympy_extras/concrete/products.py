"""The evaluation of products (SymPy's ``Product.doit``, ``product``,
``Product._eval_product``): definite products of few factors factor by
factor, polynomials by their roots and rising factorials, products of
factors and powers piece by piece (the exponents summed).

Ported from SymPy's ``sympy.concrete.products`` (the Kronecker delta
products in :mod:`~sympy_extras.concrete.delta`). A polynomial factor
whose coefficients our Poly does not take (SymPy's ``EX``) is taken by
the closed forms of its roots (the native ``ex_roots``); the module loads
no SymPy.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.concrete.products import product
>>> k, n, x = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('x')
>>> product(k, (k, 1, n)), product(x**k, (k, 1, n)), product(k**2 + k, (k, 1, 3))
(factorial(n), x**(n**2/2 + n/2), 144)
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/concrete/products.py (Product.doit,
# Product._eval_product, Product._eval_product_direct, product)
# (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed; the polynomials over EX by the native ex_roots.
# ---------------------------------------------------------------------
from __future__ import annotations

from typing import Optional

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, NaN
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol

from .expr_with_limits import LimitLike, Limits, Product, product_

__all__ = ['product', 'product_doit', 'eval_product', 'with_product_special_values']

ONE = Integer(1)


def _e(b: Basic) -> Expr:
    assert isinstance(b, Expr)
    return b


# PORTED FROM SYMPY: sympy/concrete/products.py:Product._eval_product_direct
def _eval_product_direct(term: Expr, limits: Limits) -> Expr:
    k, a, n = limits
    count = n - a + 1
    assert isinstance(count, Integer)
    return mul(*[_e(term.subs(k, a + j)) for j in range(count.p)])


def _doit(term: Expr, limits: Limits) -> Expr:
    p = product_(term, limits)
    return product_doit(p) if isinstance(p, Product) else p


# PORTED FROM SYMPY: sympy/concrete/products.py:Product._eval_product
def eval_product(term: Expr, limits: Limits) -> Optional[Expr]:
    """The product of ``term`` over one limit, ``None`` when no method
    works."""
    from sympy_extras.core.exprtools import factor_terms
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.special.tensor_functions import KroneckerDeltaNode
    from sympy_extras.polys.polyerrors import CoercionFailed
    from sympy_extras.polys.polyroots import roots
    from sympy_extras.polys.polytools import Poly
    from .summations import summation
    k, a, n = limits
    if k not in term.free_symbols:
        if (term - 1).is_zero is True:
            return ONE
        return term**(n - a + 1)
    if a == n:
        return _e(term.subs(k, a))
    if term.has(KroneckerDeltaNode):
        delta = _through_delta(term, limits)
        if delta is not None:
            return delta
    dif = n - a
    definite = isinstance(dif, Integer)
    if isinstance(dif, Integer) and dif.p < 100:
        return _eval_product_direct(term, limits)
    if term.is_polynomial(k):
        try:
            poly = Poly(term, k)
        except (CoercionFailed, NotImplementedError):
            return _eval_polynomial_ex(term, limits)
        A: Expr = ONE
        B: Expr = ONE
        D: Expr = ONE
        found = roots(poly)
        assert isinstance(found, dict)
        M = 0
        for r, m in found.items():
            M += m
            A = A * rf(a - r, n - a + 1)**m
            D = D * (k - r)**m
        # SymPy builds Q = prod((n - r)**m), a constant in k, and takes the
        # product of quo(poly, Q.as_poly(k)), the whole polynomial again:
        # wrong when some roots are found (SymPy then fails with an
        # AttributeError), and a recursion without end when none is. The
        # remaining factor is the monic cofactor of the roots found, and
        # with no root found the other methods are tried (issue #25)
        if M > 0:
            if M < poly.degree():
                B = _doit(poly.quo(Poly(D, k)).monic().as_expr(), (k, a, n))
            return poly.LC()**(n - a + 1) * A * B
    if isinstance(term, Add):
        factored = factor_terms(term, fraction=True)
        if isinstance(factored, Mul):
            return eval_product(factored, (k, a, n))
    elif isinstance(term, Mul):
        factors = [f for f in term.args if isinstance(f, Expr)]
        without_k = mul(*[f for f in factors if not f.has(k)])
        with_k = [f for f in factors if f.has(k)]
        if len(with_k) >= 2:
            exclude: list[Expr] = []
            include: list[Expr] = []
            for t in with_k:
                p = eval_product(t, (k, a, n))
                if p is not None:
                    exclude.append(p)
                else:
                    include.append(t)
            if not exclude:
                return None
            arg = mul(*include)
            return without_k**(n - a + 1) * mul(*exclude) * _doit(arg, (k, a, n))
        p1 = eval_product(with_k[0], (k, a, n))
        if p1 is None:
            p1 = _doit(with_k[0], (k, a, n))
        return without_k**(n - a + 1) * p1
    elif isinstance(term, Pow):
        base, exponent = _e(term.args[0]), _e(term.args[1])
        if not base.has(k):
            s = summation(exponent, (k, a, n))
            return base**s
        if not exponent.has(k):
            p2 = eval_product(base, (k, a, n))
            if p2 is not None:
                return p2**exponent
    elif isinstance(term, Product):
        evaluated = product_doit(term)
        f = eval_product(evaluated, limits)
        if f is None:
            return product_(evaluated, limits)
        return f
    if definite:
        return _eval_product_direct(term, limits)
    return None


# PORTED FROM SYMPY: sympy/concrete/products.py:Product._eval_product (a polynomial over EX)
def _eval_polynomial_ex(term: Expr, limits: Limits) -> Optional[Expr]:
    """The product of a polynomial in ``k`` whose coefficients our Poly
    does not take (``I``, ``sqrt(2)``, floats: SymPy's ``EX`` and the
    other domains) by its roots (the closed forms of the native
    ``ex_roots``): ``LC**(n - a + 1)*prod(rf(a - r, n - a + 1)**m)``;
    ``None`` when they are not found (SymPy's recursion on the cofactor
    would not end) or only some of them are."""
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.polys.polyroots import ex_roots
    from .gosper import _UPoly
    k, a, n = limits
    try:
        poly = _UPoly.of(term, k)
    except ValueError:
        return None
    try:
        found = ex_roots(poly.as_expr(k), k)
    except NotImplementedError:
        return None
    if not found:
        return None
    counts: list[tuple[Expr, int]] = []
    for r in found:
        for index, (s, m) in enumerate(counts):
            if s == r:
                counts[index] = (s, m + 1)
                break
        else:
            counts.append((r, 1))
    A: Expr = ONE
    M = 0
    for r, m in counts:
        M += m
        A = A * rf(a - r, n - a + 1)**m
    if M < poly.degree():
        # SymPy's quo(poly, Q.as_poly(k)) divides by a constant in k (issue
        # #25): the cofactor of the roots found is not known here
        return None
    return poly.lc()**(n - a + 1) * A


def _through_delta(term: Expr, limits: Limits) -> Optional[Expr]:
    """SymPy's ``deltaproduct`` when the delta is simple."""
    from .delta import _has_simple_delta, deltaproduct
    if not _has_simple_delta(term, limits[0]):
        return None
    return deltaproduct(term, limits)


# PORTED FROM SYMPY: sympy/concrete/products.py:Product.doit
def product_doit(p: Product, deep: bool = True, special_values: bool = True) -> Expr:
    """The product evaluated: each limit by :func:`eval_product`, the
    product kept where no method works; with ``special_values`` a case for
    the isolated values of the parameters at which the closed form is
    undefined (:func:`with_product_special_values`)."""
    from sympy_extras.simplify.powsimp import powsimp
    from .summations import _dummy_with_inherited_properties
    reps: dict[Basic, Basic] = {}
    for xab in p.limits:
        d = _dummy_with_inherited_properties(xab)
        if d is not None:
            reps[xab[0]] = d
    if reps:
        undo = {v: k for k, v in reps.items()}
        replaced = p.xreplace(reps)
        assert isinstance(replaced, Product)
        return _e(product_doit(replaced, deep, special_values).xreplace(undo))
    f = p.function
    for index, limit in enumerate(p.limits):
        i, a, b = limit
        dif = b - a
        if dif.is_integer is True and dif.is_negative is True:
            a, b = b + 1, a - 1
            f = 1 / f
        g = eval_product(f, (i, a, b))
        if g is None or isinstance(g, NaN):
            return product_(powsimp(f), *p.limits[index:])
        if special_values:
            g = with_product_special_values(g, f, (i, a, b))
        f = g
    if deep:
        return f.doit()
    return powsimp(f)


def product(f: ExprLike, *limits: LimitLike, special_values: bool = True) -> Expr:
    """The product of ``f`` over the limits (SymPy's ``product``:
    ``Product(f, *limits).doit(deep=False)``), with a case for the
    isolated values of the parameters at which the closed form is
    undefined unless ``special_values`` is ``False``."""
    p = product_(to_expr(f), *limits)
    if not isinstance(p, Product):
        return p
    return product_doit(p, deep=False, special_values=special_values)


def with_product_special_values(value: Expr, term: Expr, limits: Limits) -> Expr:
    """``value``, the product of ``term`` over ``limits`` (bounds which
    are not both integers), with a case for each isolated value of the
    parameters of ``term`` at which it is undefined and the factors are
    defined, the product computed again there
    (:func:`sympy_extras._special_values.with_special_values`): the
    product of ``a*k + 1`` from 0 to ``n``, ``a**(n + 1)*RisingFactorial(1/a,
    n + 1)``, was undefined at ``a = 0``, where it is 1.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete.products import product
    >>> k, n, a = Symbol('k', integer=True), Symbol('n', integer=True), Symbol('a')
    >>> product(a*k + 1, (k, 1, n))
    Piecewise((1, Eq(a, 0)), (a**n*RisingFactorial(1 + 1/a, n), True))
    """
    from sympy_extras._special_values import Point, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    from sympy_extras.core.numbers import ComplexInfinity
    from .karr import _pole_in_range
    k, a, n = limits
    if isinstance(a, Integer) and isinstance(n, Integer):
        return value
    excluded = {k} | a.free_symbols | n.free_symbols
    parameters = sorted((s for s in term.free_symbols - excluded if isinstance(s, Symbol)), key=lambda s: s.name)
    if not parameters:
        return value

    def at(point: Point) -> Expr:
        return _e(term._xreplace_evaluated({s: v for s, v in point.items()}))

    def defined(point: Point) -> bool:
        factor = at(point)
        return not factor.has(NaN, ComplexInfinity) and not _pole_in_range(factor, k, a, n)

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        factor = at(point)
        found = eval_product(factor, (k, a, n))
        return product_(factor, (k, a, n)) if found is None else found
    return with_special_values(value, parameters, None, compute, defined)
