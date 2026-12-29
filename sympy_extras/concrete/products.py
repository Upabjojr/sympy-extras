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

import math
from dataclasses import dataclass
from typing import Optional

from sympy_extras.core.parameters import evaluating
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.logic import Boolean, and_, false, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, oo
from sympy_extras.core.power import Pow
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol

from .expr_with_limits import LimitLike, Limits, Product, product_
from .gosper import _UPoly

__all__ = ['product', 'product_doit', 'eval_product', 'with_product_special_values', 'infinite_rational_product',
           'plain_factorials', 'mahler_telescoper', 'telescoping_product']

ONE = Integer(1)
ZERO = Integer(0)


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
        if isinstance(n, Infinity) and not isinstance(a, NegativeInfinity):
            # (the product of a constant to infinity converges where it is 1: (2**(a - b))**oo had no case a = b)
            from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
            conditions = _unit_conditions(term)
            cases = _isolated_points(term, k, a, conditions) if conditions is not None else None
            if isinstance(cases, Piecewise):
                return piecewise(*[(pair.expr, pair.cond) for pair in cases.args[:-1]], (term**(n - a + 1), true))
        return term**(n - a + 1)
    if term.is_commutative is False:
        return _noncommutative_product(term, limits)
    if isinstance(n, Infinity) and not isinstance(a, NegativeInfinity):
        if _is_rational_in(term, k):
            return infinite_rational_product(term, k, a)
        exponent = _exponent_of(term, k)
        if exponent is not None:
            # exp(h(k)) or c**h(k): the product converges with the sum of h, at isolated values of the
            # parameters for a sum which diverges for the others (exp((a - b)/k) at a = b)
            from ._common_zeros import sum_convergence_conditions
            parameters = sorted((s for s in exponent.free_symbols - {k} - a.free_symbols if isinstance(s, Symbol)),
                                key=lambda s: s.name)
            conditions = sum_convergence_conditions(exponent, k, parameters) if parameters else None
            if conditions is not None:
                isolated = _isolated_points(term, k, a, conditions)
                if isolated is not None:
                    return isolated
    if isinstance(a, NegativeInfinity) and not isinstance(n, Infinity):
        if _is_rational_in(term, k):
            return infinite_rational_product(_e(term._xreplace_evaluated({k: -k})), k, -n)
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
            if poly.is_ex:
                # algebraic coefficients: the roots below are over QQ and
                # polynomial domains
                raise CoercionFailed('the coefficients of %s are in EX' % (poly,))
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
    if not (isinstance(term, Pow) and not term.base.has(k)):
        # (not SymPy's: cos(x/2**k), 1 + x**(2**k), telescoping by the doubling of their arguments; x**(2**k) is
        # x**(sum of 2**k) below)
        telescoped = telescoping_product(term, limits)
        if telescoped is not None:
            return telescoped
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
            rest = _doit(arg, (k, a, n))
            if isinstance(n, Infinity) and rest.has(Product):
                # (the products of the factors to infinity may be 0 and oo, the product of all of them is
                # not: SymPy gives 0 for that of (1 + x**(1/2**k))/2, which is (x - 1)/log(x))
                return None
            return without_k**(n - a + 1) * mul(*exclude) * rest
        p1 = eval_product(with_k[0], (k, a, n))
        if p1 is None:
            p1 = _doit(with_k[0], (k, a, n))
        if isinstance(n, Infinity) and without_k != ONE and p1.has(Product):
            # (as above: 0*Product(...) for the constant factor 1/2)
            return None
        return without_k**(n - a + 1) * p1
    elif isinstance(term, Pow):
        base, exponent = _e(term.args[0]), _e(term.args[1])
        if not base.has(k):
            s = summation(exponent, (k, a, n))
            return base**s
        if not exponent.has(k):
            p2 = _power_product(base, exponent, limits)
            if p2 is not None:
                return p2
    elif isinstance(term, Product):
        evaluated = product_doit(term)
        # (a product which stays one: SymPy evaluates it again without end, sympy/sympy#31288 P9)
        if not isinstance(evaluated, Product):
            return eval_product(evaluated, limits)
    if definite:
        return _eval_product_direct(term, limits)
    return None


def _noncommutative_product(term: Expr, limits: Limits) -> Optional[Expr]:
    """The product of a term which does not commute, the factors in the
    order of the index (as the product of its terms one by one): the
    product of its commutative factors times its non-commutative part to
    the number of terms, when that part does not depend on the index, or
    times its base to the sum of the exponents, when it is a power of one
    base which does not (the powers of one base commute with one
    another); term by term over a range of fewer than 100 integers;
    ``None`` otherwise. The factors were taken apart as if they
    commuted: the product of ``A**k*B`` from 1 to ``n`` was
    ``B**n*A**(n**2/2 + n/2)``, ``B**2*A**3`` at ``n = 2`` where it is
    ``A*B*A**2*B``, and a polynomial in ``k`` with a non-commutative
    coefficient, ``A*k``, raised a ``PolynomialError``
    (sympy/sympy#32058 SP3, SP14)."""
    from .summations import summation
    k, a, n = limits
    count = n - a + 1
    factors = [f for f in term.args if isinstance(f, Expr)] if isinstance(term, Mul) else [term]
    ordered = [f for f in factors if f.is_commutative is not True]
    scalar = eval_product(mul(*[f for f in factors if f.is_commutative is True]), limits)
    if scalar is not None:
        if all(k not in f.free_symbols for f in ordered):
            return scalar * mul(*ordered)**count
        power = ordered[0] if len(ordered) == 1 else None
        if isinstance(power, Pow) and k not in power.base.free_symbols:
            return scalar * power.base**summation(power.exp, limits)
    if isinstance(count, Integer) and 0 <= count.p <= 100:
        return _eval_product_direct(term, limits)
    return None


#: the integers below the range at which a zero or a pole of a base is looked for
_ZEROS_BELOW = 50


def _power_product(base: Expr, exponent: Expr, limits: Limits) -> Optional[Expr]:
    """The product of ``base**exponent``, the exponent free of the index:
    the power of the product of the bases for an integer exponent and for
    bases which are not negative. A constant factor ``c`` of a polynomial
    base is taken out before (``sqrt(-k)`` is ``I*sqrt(k)`` for ``k > 0``);
    ``None`` when the signs are not known. SymPy takes the power of the
    product always: ``sqrt(-4)*sqrt(-3)`` as ``sqrt(12)``
    (sympy/sympy#31288, P1)."""
    k, a, n = limits
    if exponent.is_integer is True:
        whole = eval_product(base, limits)
        return None if whole is None else whole**exponent
    constant: Expr = ONE
    if not _not_negative_over(base, limits):
        try:
            p = _UPoly.of(base, k)
        except ValueError:
            return None
        constant = p.lc()
        base = p.monic().as_expr(k)
        if constant == ONE or not _not_negative_over(base, limits):
            return None
    whole = eval_product(base, limits)
    if whole is None or constant == ONE:
        return None if whole is None else whole**exponent
    return constant**(exponent * (n - a + 1)) * whole**exponent


def _not_negative_over(base: Expr, limits: Limits) -> bool:
    """Whether the values of ``base`` in the range are known not to be
    negative, those between the bounds of a reversed range as well (Karr's
    convention) when the range may be one, up to the first zero or pole
    below the lower bound: beyond it the product of the bases is 0 or
    ``zoo`` as the one of their powers."""
    from sympy_extras._timeout import attempt
    from sympy_extras.assumptions.ask import ask
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.settings import settings
    k, a, n = limits
    whole = Dummy(k.name, integer=True)
    seconds = None if settings.timeout is None else settings.timeout / 10

    def known(e: Expr, *conditions: Boolean) -> bool:
        if e.is_nonnegative is True:
            return True
        if e.is_nonnegative is False:
            return False
        return attempt(lambda: ask(e >= 0, conditions), seconds, native=True) is True

    anywhere = _e(base.subs(k, whole))
    if known(anywhere):
        return True
    inside: list[Boolean] = [bound for bound in (whole >= a, whole <= n) if bound is not true] \
        if a.is_extended_real is True and n.is_extended_real is True else []
    offset = Dummy('offset', integer=True, nonnegative=True)
    if not (known(_e(base.subs(k, a + offset))) or (inside and known(anywhere, *inside))):
        return False
    if (n - a + 1).is_extended_nonnegative is True:
        return True
    for step in range(1, _ZEROS_BELOW):
        value = _e(base.subs(k, a - step))
        if value.is_zero is True or isinstance(value, ComplexInfinity):
            return True
        if value.is_nonnegative is not True:
            return False
    return False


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


_CANCEL_SECONDS = 5.0
_GAMMASIMP_SECONDS = 5.0
_MAX_POINTS = 8


def _is_rational_in(term: Expr, k: Symbol) -> bool:
    return term.is_rational_function(k) is True


def _roots_of(p: _UPoly, k: Symbol) -> Optional[list[Expr]]:
    """The roots of ``p`` with their multiplicities (rational numbers,
    radicals or ``CRootOf`` for rational coefficients, else the closed
    forms of ``roots`` or ``ex_roots``), ``None`` when not all are
    found."""
    from sympy_extras.polys.complexrootof import all_roots
    from sympy_extras.polys.polyerrors import CoercionFailed, PolynomialError
    from sympy_extras.polys.polyroots import ex_roots, roots
    from sympy_extras.polys.polytools import Poly
    d = p.degree()
    if d <= 0:
        return []
    e = p.as_expr(k)
    if all(isinstance(c, Rational) for c in p.c):
        return all_roots(e, k)
    found: list[Expr] = []
    try:
        counted = roots(Poly(e, k))
        assert isinstance(counted, dict)
        for r, multiplicity in counted.items():
            found.extend([r] * multiplicity)
    except (CoercionFailed, NotImplementedError, PolynomialError):
        try:
            found = ex_roots(e, k)
        except NotImplementedError:
            return None
    return found if len(found) == d else None


def infinite_rational_product(term: Expr, k: Symbol, m: Expr) -> Optional[Expr]:
    """The product of ``term``, a rational function of ``k``, from ``m``
    to infinity, the limit of the partial products; ``None`` when it is
    not found or does not exist.

    With ``term = c*prod(k - alpha_i)/prod(k - beta_j)`` (``alpha_i``,
    ``beta_j`` the roots of the numerator and the denominator in lowest
    terms) the partial product up to ``N`` is ``c**(N - m + 1)*prod(
    Gamma(N + 1 - alpha_i)/Gamma(m - alpha_i))*prod(Gamma(m - beta_j)/
    Gamma(N + 1 - beta_j))``, whose limit is ``prod(Gamma(m - beta_j))/
    prod(Gamma(m - alpha_i))`` when the degrees are equal, ``c = 1`` and
    ``sum(alpha_i) = sum(beta_j)`` (otherwise it is ``0``, infinite or
    does not exist: ``None``). A root of the denominator at an integer of
    the range is a factor which is undefined (``None``); a root of the
    numerator there, a factor zero: the product is ``0`` (the partial
    products are zero from that factor on). The quotient of gamma
    functions is simplified by ``gammasimp``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, Integer
    >>> from sympy_extras.concrete.products import infinite_rational_product
    >>> k, a = Symbol('k', integer=True), Symbol('a')
    >>> infinite_rational_product(1 - 1/k**2, k, Integer(2))
    1/2
    >>> infinite_rational_product(1 - a**2/k**2, k, Integer(1))
    sin(pi*a)/(pi*a)
    >>> infinite_rational_product((k - 3)/(k + 1), k, Integer(1))
    0
    >>> infinite_rational_product(1 + 1/k, k, Integer(1)) is None
    True

    References
    ==========

    .. [1] E. T. Whittaker, G. N. Watson, A Course of Modern Analysis,
       section 12.13.
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polytools import cancel
    numerator, denominator = term.as_numer_denom()
    if isinstance(m, Integer):
        poles = [r for r in _integer_roots(denominator, k) if r.p >= m.p]
        if poles:
            # a factor undefined, 0/0 too (cancel would remove it); the
            # values of the parameter which cancel the factor are cases
            return _isolated_points(term, k, m, [_e(numerator._xreplace_evaluated({k: r})) for r in poles])
    reduced = attempt(lambda: cancel(term), _CANCEL_SECONDS, native=True)
    if reduced is None:
        return None
    if k not in reduced.free_symbols:
        return ONE if reduced == ONE else None
    numerator, denominator = reduced.as_numer_denom()
    try:
        P = _UPoly.of(numerator, k)
        Q = _UPoly.of(denominator, k)
    except ValueError:
        return None
    if isinstance(m, Integer) and any(r.p >= m.p for r in _integer_roots(numerator, k)):
        # the partial products are 0 from that factor on
        return Integer(0)
    d = max(P.degree(), Q.degree())
    conditions = [cancel(P.nth(j)*Q.lc() - Q.nth(j)*P.lc()) for j in (d, d - 1)] + [cancel(P.lc() - Q.lc())]
    if P.degree() != Q.degree() or any(c != 0 for c in conditions):
        return _isolated_points(term, k, m, conditions)
    return _gamma_quotient(P, Q, k, m)


def _unit_conditions(term: Expr) -> Optional[list[Expr]]:
    """Expressions whose common zeros are the values of the parameters at
    which ``term`` (free of the index) is 1: the exponent of a power of a
    positive number other than 1 or of an exponential, ``term - 1`` for a
    rational function of the parameters; ``None`` otherwise."""
    from sympy_extras.functions.elementary.exponential import Exp
    if isinstance(term, Exp):
        return [term.args[0]]
    if isinstance(term, Pow) and term.base.is_number and term.base.is_positive is True \
            and (term.base - 1).is_zero is False:
        return [term.exp]
    symbols = [s for s in term.free_symbols if isinstance(s, Symbol)]
    if symbols and term.is_rational_function(*symbols):
        return [term - 1]
    return None


def _exponent_of(term: Expr, k: Symbol) -> Optional[Expr]:
    """``h`` when ``term`` is ``exp(h)`` or ``c**h`` for a positive number
    ``c`` other than 1, ``h`` a rational function of ``k`` (times the
    logarithm of ``c``, which does not change where the sum of ``h``
    converges)."""
    from sympy_extras.functions.elementary.exponential import Exp
    h: Optional[Expr] = None
    if isinstance(term, Exp):
        h = term.args[0]
    elif isinstance(term, Pow) and term.base.is_number and term.base.is_positive is True \
            and (term.base - 1).is_zero is False:
        h = term.exp
    if h is None or not h.has(k) or not h.is_rational_function(k):
        return None
    return h


def _integer_roots(polynomial: Expr, k: Symbol) -> list[Integer]:
    """The integer roots of ``polynomial`` in ``k`` (those of its linear
    factors), whatever its other coefficients."""
    from sympy_extras._timeout import attempt
    from sympy_extras.polys.polytools import Poly, cancel, factor_list
    if not polynomial.has(k):
        return []
    factored = attempt(lambda: factor_list(polynomial, k), _CANCEL_SECONDS, native=True)
    if factored is None:
        return []
    found: list[Integer] = []
    for factor_, _ in factored[1]:
        p = Poly(factor_, k)
        if p.degree() != 1:
            continue
        root = cancel(-p.nth(0)/p.LC())
        if isinstance(root, Integer):
            found.append(root)
    return found


def _isolated_points(term: Expr, k: Symbol, m: Expr, conditions: list[Expr]) -> Optional[Expr]:
    """The product of ``term`` from ``m`` to infinity, which does not
    converge or has an undefined factor for the generic values of its
    parameters, at the real points where the ``conditions`` (expressions
    whose numerators vanish there: the conditions of convergence, the
    numerator at a pole) hold, as ``Piecewise`` cases before the
    unevaluated product (:func:`~sympy_extras.concrete._common_zeros.common_zeros`:
    isolated values of one parameter, and for two parameters the points
    and the curves, ``Eq(a + b, 1)`` for ``(k + a)*(k + b)/(k*(k + 1))``,
    which had none); ``None`` when there are none."""
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from ._common_zeros import common_zeros
    parameters = sorted((s for s in term.free_symbols - {k} - m.free_symbols if isinstance(s, Symbol)),
                        key=lambda s: s.name)
    if not parameters or len(parameters) > 2:
        return None
    pairs: list[tuple[Expr, Boolean]] = []
    for condition, rule in common_zeros(conditions, parameters)[:_MAX_POINTS]:
        at = _e(term._xreplace_evaluated({p: v for p, v in rule.items()}))
        value: Optional[Expr] = ONE if at == ONE else None
        if at.has(k):
            # (with the special values of the parameters left: the product of (k**2 + a*k + b)/(k**2 + 1) at
            # a = 0, sin(pi*sqrt(-b))/(sqrt(-b)*sinh(pi)), at b = 0 too)
            inner = product_(at, (k, m, oo))
            value = product_doit(inner, deep=False) if isinstance(inner, Product) else inner
            if isinstance(value, Product):
                value = None
        if value is None or value.has(NaN, ComplexInfinity):
            continue
        if isinstance(value, Piecewise):
            # (the cases of the product on the curve, with the condition of the curve)
            for pair in value.args:
                if not isinstance(pair.expr, Product):
                    pairs.append((pair.expr, and_(condition, pair.cond)))
        else:
            pairs.append((value, condition))
    if not pairs:
        return None
    return piecewise(*pairs, (product_(term, (k, m, oo)), true))


def _gamma_quotient(P: _UPoly, Q: _UPoly, k: Symbol, m: Expr) -> Optional[Expr]:
    """``prod(Gamma(m - beta))/prod(Gamma(m - alpha))`` over the roots of
    ``Q`` and ``P``, simplified by ``gammasimp`` when no root is a
    ``CRootOf``."""
    from sympy_extras._timeout import attempt
    from sympy_extras.core.function import expand
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.polys.complexrootof import ComplexRootOf
    from sympy_extras.simplify.gammasimp import gammasimp
    alphas = _roots_of(P, k)
    betas = _roots_of(Q, k)
    if alphas is None or betas is None:
        return None
    for r in list(alphas):
        # a factor which cancel left (coefficients it does not take)
        if r in betas:
            alphas.remove(r)
            betas.remove(r)
    value = mul(*[gamma(m - r) for r in betas]) / mul(*[gamma(m - r) for r in alphas])
    if value.has(NaN, ComplexInfinity):
        return None
    if value.has(ComplexRootOf):
        return value
    simplified = attempt(lambda: gammasimp(value), _GAMMASIMP_SECONDS, native=True)
    if simplified is None or simplified.has(NaN, ComplexInfinity) or _periodic_poles(simplified):
        return value
    if simplified.free_symbols and _size(simplified) > _size(value):
        # (gammasimp's pi/sin(pi*x) with the polynomial factors of the
        # shifts: their zeros, removable, would each need a case)
        return value
    if isinstance(simplified, Mul):
        # (1 - I)*(1 + I)*sinh(pi)/(2*pi): the constant factors expanded
        factors = [f for f in simplified.args if isinstance(f, Expr)]
        constant = mul(*[f for f in factors if not f.free_symbols])
        expanded = attempt(lambda: expand(constant), _GAMMASIMP_SECONDS, native=True)
        if expanded is not None:
            return mul(expanded, *[f for f in factors if f.free_symbols])
    return simplified


def _size(e: Expr) -> int:
    from sympy_extras.core.basic import preorder_traversal
    return sum(1 for _ in preorder_traversal(e))


def _periodic_poles(e: Expr) -> bool:
    """Whether ``e`` divides by a trigonometric or hyperbolic function of
    its parameters: ``gammasimp`` writes ``gamma(x)*gamma(1 - x)`` as
    ``pi/sin(pi*x)``, undefined at every integer ``x`` where the product
    of the gamma functions in a quotient may be finite (the product of
    ``(a + k**2 + 4*k + 11)/(k**2 + 4*k + 6)`` from 3 at ``a = -8``):
    infinitely many isolated values which cannot all get cases."""
    from sympy_extras.core.basic import preorder_traversal
    from sympy_extras.functions.elementary.hyperbolic import Coth, Cosh, Csch, Sech, Sinh, Tanh
    from sympy_extras.functions.elementary.trigonometric import Cos, Cot, Csc, Sec, Sin, Tan
    for node in preorder_traversal(e):
        if not isinstance(node, Expr) or not node.free_symbols:
            continue
        if isinstance(node, (Tan, Cot, Sec, Csc, Tanh, Coth, Sech, Csch)):
            return True
        if isinstance(node, Pow) and _e(node.args[1]).is_negative is True \
                and _e(node.args[0]).has(Sin, Cos, Sinh, Cosh):
            return True
    return False


def _through_delta(term: Expr, limits: Limits) -> Optional[Expr]:
    """SymPy's ``deltaproduct`` when the delta is simple."""
    from .delta import _has_simple_delta, deltaproduct
    if not _has_simple_delta(term, limits[0]):
        return None
    return deltaproduct(term, limits)


# PORTED FROM SYMPY: sympy/concrete/products.py:Product.doit
@evaluating
def product_doit(p: Product, deep: bool = True, special_values: bool = True) -> Expr:
    """The product evaluated: each limit by :func:`eval_product`, the
    product kept where no method works; with ``special_values`` a case for
    the isolated values of the parameters at which the closed form is
    undefined (:func:`with_product_special_values`)."""
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.simplify.powsimp import powsimp
    from .summations import _dummy_with_inherited_properties
    reps: dict[Basic, Basic] = {}
    for xab in p.limits:
        d = _dummy_with_inherited_properties(xab)
        if d is not None:
            reps[xab[0]] = d
    if reps:
        undo = {v: k for k, v in reps.items()}
        # (the bound variables only: SymPy also replaces the free k of Product(k, (k, 1, 3), (j, 1, Abs(k))), which
        # then is positive, 6**k for 6**Abs(k), sympy/sympy#31288 P3)
        replaced = p._rename_bound(reps)
        assert isinstance(replaced, Product)
        return _e(product_doit(replaced, deep, special_values).xreplace(undo))
    f = p.function
    for index, limit in enumerate(p.limits):
        i, a, b = limit
        given = f
        if deep:
            # (the limits evaluated, as in sum_doit)
            a, b = a.doit(), b.doit()
        dif = b - a
        if dif.is_integer is True and dif.is_negative is True:
            a, b = b + 1, a - 1
            f = 1 / f
        g = eval_product(f, (i, a, b))
        if g is None or isinstance(g, NaN):
            # (the factor before it was inverted for the reversed limits, which are not swapped here: SymPy returns
            # the reciprocal of the product, sympy/sympy#31288 P2)
            return product_(powsimp(given), *p.limits[index:])
        if not (isinstance(a, Integer) and isinstance(b, Integer)):
            # (not SymPy's: RisingFactorial(2, n)/factorial(n) is n + 1)
            g = plain_factorials(g)
        if special_values:
            g = with_product_special_values(g, f, (i, a, b))
        f = g
    if deep and not isinstance(f, Piecewise):
        # (a Piecewise with the unevaluated product as its last case: Product((k**2 + a*k)/(k**2 + 1), (k, 1,
        # oo)).doit() evaluated it again and again, a Piecewise nested 200 deep)
        return f.doit()
    if not any(isinstance(node, Pow) and not isinstance(node.exp, Integer) for node in f.atoms(Pow)):
        # (no powers to combine: powsimp would rebuild (n + 1)/(2*n), the product of 1 - 1/k**2, as
        # (n/2 + 1/2)/n)
        return f
    return powsimp(f)


@evaluating
def product(f: ExprLike, *limits: LimitLike, special_values: bool = True) -> Expr:
    """The product of ``f`` over the limits (SymPy's ``product``:
    ``Product(f, *limits).doit(deep=False)``), with a case for the
    isolated values of the parameters at which the closed form is
    undefined unless ``special_values`` is ``False``. The factors are
    multiplied in the order of the index: a factor which does not commute
    has a closed form only where that order does not matter (see
    docs/conventions.md, "Products of factors which do not commute")."""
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


# ---------------------------------------------------------------------
# rising factorials over factorials (not SymPy's)

def plain_factorials(e: Expr) -> Expr:
    """``e`` with the rising factorials and factorials of each class whose
    exponents add up to 0 written as the rational function they are:
    ``rf(x, N)`` and ``rf(y, M)`` are in one class when ``x - y`` and ``N -
    M`` are integers (``factorial(N)`` is ``rf(1, N)``), and then
    ``rf(y, M) = rf(x, N)*rf(x + N, (y + M) - (x + N))/rf(x, y - x)`` with
    the rising factorials of integer lengths written as products. The
    factors of the other classes are kept: ``rf(2, n)/factorial(n)`` is
    ``n + 1``, ``rf(1/2, n)/factorial(n)`` stays.

    The two are equal wherever ``e`` is defined (the identity of
    ``Gamma(z + d)/Gamma(z)`` with the finite products); the rational
    function may be defined where ``e`` is not, ``0*zoo`` at a pole of a
    factorial.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.functions import rf, factorial
    >>> from sympy_extras.concrete.products import plain_factorials
    >>> n = Symbol('n', integer=True)
    >>> plain_factorials(rf(2, n)/factorial(n)), plain_factorials(rf(3, n - 1)*factorial(n - 1)/rf(2, n - 1)**2)
    (n + 1, (n + 1)/(2*n))
    >>> from sympy_extras.core import Rational
    >>> plain_factorials(rf(Rational(1, 2), n)/factorial(n))
    RisingFactorial(1/2, n)/factorial(n)
    """
    from sympy_extras.functions.combinatorial.factorials import Factorial, RisingFactorial
    from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
    from sympy_extras.polys.polytools import factor
    if isinstance(e, Piecewise):
        return piecewise(*[(plain_factorials(pair.expr), pair.cond) for pair in e.args])
    if not e.has(RisingFactorial, Factorial):
        return e
    pieces: list[tuple[Expr, Expr, int]] = []
    others: list[Expr] = []
    for factor_ in Mul.make_args(e):
        base, exponent = (factor_.base, factor_.exp) if isinstance(factor_, Pow) else (factor_, ONE)
        if isinstance(exponent, Integer) and isinstance(base, RisingFactorial):
            pieces.append((_e(base.args[0]), _e(base.args[1]), exponent.p))
        elif isinstance(exponent, Integer) and isinstance(base, Factorial):
            pieces.append((ONE, _e(base.args[0]), exponent.p))
        else:
            others.append(factor_)
    classes: list[list[tuple[Expr, Expr, int]]] = []
    for piece in pieces:
        for group in classes:
            x0, N0, _ = group[0]
            if isinstance(piece[0] - x0, Integer) and isinstance(piece[1] - N0, Integer):
                group.append(piece)
                break
        else:
            classes.append([piece])
    changed = False
    for group in classes:
        x0, N0, _ = group[0]
        if sum(p for _, _, p in group) != 0:
            others.extend(_rf_or_factorial(x, N)**p for x, N, p in group)
            continue
        changed = True
        for x, N, p in group:
            top = (x + N) - (x0 + N0)
            bottom = x - x0
            assert isinstance(top, Integer) and isinstance(bottom, Integer)
            others.append((_shifted_product(x0 + N0, top.p)/_shifted_product(x0, bottom.p))**p)
    if not changed:
        return e
    return factor(mul(*others))


def _rf_or_factorial(x: Expr, N: Expr) -> Expr:
    from sympy_extras.functions.combinatorial.factorials import factorial, rf
    return factorial(N) if x == ONE else rf(x, N)


def _shifted_product(z: Expr, d: int) -> Expr:
    """``Gamma(z + d)/Gamma(z)`` for an integer ``d``: ``z*(z + 1)*...*(z +
    d - 1)``, or ``1/((z - 1)*...*(z + d))`` below 0."""
    if d >= 0:
        return mul(*[z + j for j in range(d)])
    return ONE/mul(*[z - j for j in range(1, -d + 1)])


# ---------------------------------------------------------------------
# telescoping products of doubling arguments (not SymPy's)

#: the steps of the solution of a Mahler equation
_MAHLER_STEPS = 16


def mahler_telescoper(R: Expr, u: Symbol, q: int) -> Optional[tuple[Expr, Expr]]:
    """``(c, g)`` with ``R(u) = c*g(u**q)/g(u)``, ``g`` a rational function
    of ``u`` (the solution of the Mahler equation of order 1 with a
    rational right-hand side), ``None`` when none is found: ``R`` is a
    rational function of ``u`` with rational coefficients, ``q >= 2``.

    The zeros and poles of ``R`` are those of ``g(u**q)`` and ``g(u)``. A
    zero ``h`` of ``R`` is matched with the pole ``h(u**q)`` when there is
    one (a factor ``h`` of the denominator of ``g``), else it comes from a
    factor ``p`` of the numerator of ``g`` with ``h | p(u**q)``, ``p`` the
    minimal polynomial of ``alpha**q`` for the roots ``alpha`` of ``h``
    (a resultant), the poles the other way round; the powers of ``u`` give
    ``u**m`` with ``(q - 1)*m`` their exponent. The orbits ``alpha ->
    alpha**q`` of the roots of unity end in cycles, the others need the
    matching pair: at most ``16`` steps are made, none of which may raise
    the degree of what is left above that of ``R`` plus ``q`` (a step
    which does introduces the poles ``p(u**q)`` of an unmatched zero, and
    the next ones grow ``q`` times as fast), and the solution is checked.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete.products import mahler_telescoper
    >>> u = Symbol('u')
    >>> mahler_telescoper(1 + u, u, 2)
    (1, u - 1)
    >>> mahler_telescoper(1 - u + u**2, u, 2)
    (1, u**2 + u + 1)
    >>> mahler_telescoper(1 + u + u**2, u, 3)
    (1, u - 1)

    References
    ==========

    .. [1] K. Mahler, *Arithmetische Eigenschaften der Lösungen einer
       Klasse von Funktionalgleichungen*, Math. Ann. 101 (1929), 342-366.
    """
    from sympy_extras.polys.polytools import Poly, cancel, factor_list, resultant
    numerator, denominator = cancel(R).as_numer_denom()
    if numerator == ZERO or not all(not c.free_symbols - {u} for c in (numerator, denominator)):
        return None
    try:
        P, Q = Poly(numerator, u), Poly(denominator, u)
    except (ValueError, TypeError, NotImplementedError):
        return None
    if not all(isinstance(c, Rational) for c in P.all_coeffs() + Q.all_coeffs()):
        return None

    def order_at_zero(p: Poly) -> int:
        coefficients = p.all_coeffs()[::-1]
        return next(i for i, c in enumerate(coefficients) if c != ZERO)
    e = order_at_zero(P) - order_at_zero(Q)
    if e % (q - 1):
        return None
    m = e // (q - 1)
    c = cancel(P.LC()/Q.LC())
    M = cancel(R/(c*u**e))
    v = Dummy('v')
    upper: list[Expr] = []
    lower: list[Expr] = []

    def irreducible(e: Expr) -> list[Expr]:
        return [f for f, _ in factor_list(e, u)[1] if f.has(u)]

    def image(h: Expr) -> Optional[Expr]:
        """The minimal polynomial of ``alpha**q``, ``alpha`` a root of the
        irreducible ``h``."""
        found = [f for f, _ in factor_list(resultant(h, v - u**q, u), v)[1] if f.has(v)]
        if len(found) != 1:
            return None
        return Poly(_e(found[0].subs(v, u)), u).monic().as_expr()
    first = P.degree() + Q.degree() + q
    for _ in range(_MAHLER_STEPS):
        top, bottom = M.as_numer_denom()
        if top.free_symbols == bottom.free_symbols == set():
            break
        if Poly(top, u).degree() + Poly(bottom, u).degree() > first:
            return None
        zeros = irreducible(top)
        if zeros:
            h = zeros[0]
            power = _e(h.subs(u, u**q))
            if Poly(bottom, u).rem(Poly(power, u)).is_zero:
                lower.append(h)
                M = cancel(M*power/h)
                continue
            p = image(h)
            if p is None:
                return None
            upper.append(p)
            M = cancel(M*p/_e(p.subs(u, u**q)))
            continue
        h = irreducible(bottom)[0]
        power = _e(h.subs(u, u**q))
        if Poly(top, u).rem(Poly(power, u)).is_zero:
            upper.append(h)
            M = cancel(M*h/power)
            continue
        p = image(h)
        if p is None:
            return None
        lower.append(p)
        M = cancel(M*_e(p.subs(u, u**q))/p)
    else:
        return None
    if M.free_symbols:
        return None
    c = cancel(c*M)
    g = cancel(u**m*mul(*upper)/mul(*lower))
    if cancel(c*_e(g.subs(u, u**q))/g - R) != ZERO:
        return None
    return c, g


def _kernel(term: Expr, k: Symbol) -> Optional[tuple[int, Expr, Dummy]]:
    """``(Q, t, Z)``: ``term`` written in ``Z = Q**k`` (``Q >= 2``) as ``t``,
    free of ``k``, from its powers ``q**(sigma*k + tau)`` of one integer
    ``q``, ``sigma`` an integer; ``None`` when there are none or ``k`` is
    left."""
    from math import gcd
    from sympy_extras.core.function import diff, expand
    slopes: list[tuple[Pow, int, tuple[Expr, int]]] = []
    for p in term.atoms(Pow):
        if not (isinstance(p, Pow) and isinstance(p.base, Rational) and p.exp.has(k)):
            continue
        # ((1/q)**k is q**(-k))
        sign = 1 if p.base.q == 1 else -1
        q = p.base.p if sign == 1 else p.base.q
        if (sign == -1 and p.base.p != 1) or q < 2:
            continue
        slope = diff(p.exp, k)
        rest = expand(p.exp - slope*k)
        if isinstance(slope, Integer) and slope != ZERO and not rest.has(k):
            slopes.append((p, sign*slope.p, (sign*rest, q)))
    bases = {q for _, _, (_, q) in slopes}
    if len(bases) != 1:
        return None
    base = Integer(bases.pop())
    g = 0
    for _, s, _ in slopes:
        g = gcd(g, abs(s))
    Z = Dummy('Z', positive=True)
    rule: dict[Basic, Basic] = {p: base**rest*Z**(s // g) for p, s, (rest, _) in slopes}
    t = _e(term._xreplace_evaluated(rule))
    if t.has(k):
        return None
    return base.p**g, t, Z


def _trig_nodes(e: Expr) -> list[Expr]:
    """The sines and cosines of ``e``, sorted: the first of them gives the
    form of the telescoped product, which must not depend on the order of a
    set."""
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    return sorted((node for node in e.atoms(Sin, Cos, Sinh, Cosh) if isinstance(node, Expr)), key=default_sort_key)


def _apply(name: str, x: Expr) -> Expr:
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    return {'sin': sin, 'sinh': sinh, 'cos': cos, 'cosh': cosh}[name](x)


def _constant_ratio(r: Expr, base: Expr, Z: Dummy) -> Optional[Expr]:
    """``r`` with each ``sin``, ``cos`` (``sinh``, ``cosh``) of an integer
    multiple ``j`` of ``base`` written in ``E**j`` and ``E**(-j)``, ``E`` a
    symbol for ``exp(I*base)`` (``F`` for ``exp(base)``), cancelled:
    the constant it is, ``None`` when it depends on ``E``, ``F`` or ``Z``."""
    from sympy_extras.core.numbers import I
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.polys.polytools import cancel
    E, F = Dummy('E'), Dummy('F')
    rule: dict[Basic, Basic] = {}
    for node in _trig_nodes(r):
        j = cancel(_e(node.args[0])/base)
        if not isinstance(j, Integer):
            return None
        if isinstance(node, Sin):
            rule[node] = (E**j - E**(-j))/(2*I)
        elif isinstance(node, Cos):
            rule[node] = (E**j + E**(-j))/2
        elif isinstance(node, Sinh):
            rule[node] = (F**j - F**(-j))/2
        elif isinstance(node, Cosh):
            rule[node] = (F**j + F**(-j))/2
    value = cancel(_e(r._xreplace_evaluated(rule)))
    if value.has(E, F, Z) or _trig_nodes(value):
        return None
    return value


@dataclass(frozen=True)
class _Telescoped:
    """``term(k) = c*G(k + 1)/G(k)`` with ``G(k) = G_Z(Z = Q**k)``; the
    data of the limit of ``c**N*G(N + 1)``: ``G_Z`` is ``name(scale*w)**e``
    of the argument ``w`` (``trig``), or ``g(u)`` of ``u = b**w``, and ``w``
    tends to 0 (``down``) or to infinity."""
    c: Expr
    G: Expr
    Q: int
    Z: Dummy
    down: bool
    trig: Optional[tuple[str, Expr, int, Expr]]
    power: Optional[tuple[Expr, Expr, Expr, Dummy]]


def _trig_telescoped(t: Expr, Z: Dummy, Q: int) -> Optional[_Telescoped]:
    """``t(Z) = c*G(Q*Z)/G(Z)`` with ``G = f(scale*w)**e`` (``f`` among
    ``sin``, ``cos`` or ``sinh``, ``cosh``, ``scale`` among ``1``, ``Q``,
    ``1/2``, ``Q/2``, ``e = +-1``), ``w`` the argument of whose integer
    multiples the functions of ``t`` are: ``cos(w) = sin(2*w)/(2*sin(w))``,
    checked as an identity of rational functions of ``exp(I*w/2)``."""
    from sympy_extras.functions.elementary.hyperbolic import Cosh, Sinh
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.polys.polytools import cancel
    nodes = _trig_nodes(t)
    if not nodes:
        return None
    w = _e(nodes[0].args[0])
    common = 1
    for node in nodes:
        multiple = cancel(_e(node.args[0])/w)
        if not isinstance(multiple, Rational):
            return None
        common = common*multiple.q//math.gcd(common, multiple.q)
    # (w the argument of which the others are integer multiples: x/Z of x/Z and 2*x/Z)
    w = w/common
    ratio = cancel(_e(w._xreplace_evaluated({Z: Q*Z}))/w)
    if ratio not in (Integer(Q), Rational(1, Q)):
        return None
    down = ratio == Rational(1, Q)
    # (the arguments of the candidates are w*Q**j/2, j = 0, 1)
    base = w/2
    hyperbolic = any(isinstance(node, (Sinh, Cosh)) for node in nodes)
    names = ('sinh', 'cosh') if hyperbolic else ('sin', 'cos')
    if hyperbolic and any(isinstance(node, (Sin, Cos)) for node in nodes):
        return None
    # G(k + 1)/G(k) is f(r*Q*w)**e/f(r*w)**e, r = 1, 1/2 (1 + 2*cos(2*y) = sin(3*y)/sin(y))
    for name in names:
        for scale in (ONE, Integer(Q), Rational(1, 2), Rational(Q, 2)):
            for e in (1, -1):
                G = _apply(name, scale*w)**e
                c = _constant_ratio(t*G/_e(G._xreplace_evaluated({Z: Q*Z})), base, Z)
                if c is not None and c != ZERO:
                    return _Telescoped(c, G, Q, Z, down, (name, scale, e, w), None)
    return None


def _power_telescoped(t: Expr, Z: Dummy, Q: int) -> Optional[_Telescoped]:
    """``t(Z) = c*G(Q*Z)/G(Z)`` with ``G = g(u)``, ``u = b**w(Z)`` the power
    of ``t`` whose exponent ``w`` has ``Z`` (the others integer powers of
    it), ``t`` a rational function ``R`` of ``u``: ``R(u) = c*g(u**Q)/g(u)``
    when ``w`` grows with ``Z`` (:func:`mahler_telescoper`), ``1/R(v**Q) =
    g(v**Q)/(c*g(v))`` when it decreases (``u = v**Q``)."""
    from sympy_extras.polys.polytools import cancel
    nodes = sorted((p for p in t.atoms(Pow) if isinstance(p, Pow) and p.exp.has(Z) and not p.base.has(Z)),
                   key=default_sort_key)
    if not nodes:
        return None
    first = nodes[0]
    assert isinstance(first, Pow)
    b, w = first.base, first.exp
    # (w the exponent of which the others are integer multiples: x**Z of x**(2*Z))
    multiples: list[Rational] = []
    for p in nodes:
        assert isinstance(p, Pow)
        multiple = cancel(p.exp/w)
        if p.base != b or not isinstance(multiple, Rational):
            return None
        multiples.append(multiple)
    common = 1
    for m in multiples:
        common = common*m.q//math.gcd(common, m.q)
    w = w/common
    ratio = cancel(_e(w._xreplace_evaluated({Z: Q*Z}))/w)
    if ratio not in (Integer(Q), Rational(1, Q)):
        return None
    down = ratio == Rational(1, Q)
    U = Dummy('u')
    rule: dict[Basic, Basic] = {p: U**(m*common) for p, m in zip(nodes, multiples)}
    R = cancel(_e(t._xreplace_evaluated(rule)))
    if R.has(Z):
        return None
    if down:
        V = Dummy('v')
        found = mahler_telescoper(cancel(1/_e(R.subs(U, V**Q))), V, Q)
        if found is None:
            return None
        c, g = cancel(1/found[0]), _e(found[1].subs(V, U))
    else:
        solved = mahler_telescoper(R, U, Q)
        if solved is None:
            return None
        c, g = solved
    return _Telescoped(c, _e(g.subs(U, b**w)), Q, Z, down, None, (g, b, _e(w.subs(Z, ONE)), U))


def _telescoped(term: Expr, k: Symbol) -> Optional[_Telescoped]:
    if isinstance(term, Pow) and isinstance(term.exp, Integer) and term.base.has(k):
        # (cos(x/2**k)**2: the base telescopes, its power too)
        p = term.exp.p
        found = _telescoped(term.base, k)
        if found is None:
            return None
        trig = None if found.trig is None else (found.trig[0], found.trig[1], found.trig[2]*p, found.trig[3])
        power = None if found.power is None else (found.power[0]**p, found.power[1], found.power[2], found.power[3])
        return _Telescoped(found.c**p, found.G**p, found.Q, found.Z, found.down, trig, power)
    kernel = _kernel(term, k)
    if kernel is None:
        return None
    Q, t, Z = kernel
    found = _trig_telescoped(t, Z, Q)
    return found if found is not None else _power_telescoped(t, Z, Q)


def telescoping_product(term: Expr, limits: Limits) -> Optional[Expr]:
    """The product of ``term`` over ``limits`` when ``term(k) =
    c*G(k + 1)/G(k)`` for a function ``G`` of a power ``Q**k`` (``Q >=
    2``): the partial products are ``c**(n - a + 1)*G(n + 1)/G(a)``.
    ``None`` when ``term`` is no such quotient.

    Two kinds of ``G`` are found: a power of ``sin``, ``sinh``, ``cos`` or
    ``cosh`` of a multiple of the argument of the functions of ``term``,
    the argument being multiplied or divided by ``Q`` from one factor to the
    next (``cos(y) = sin(2*y)/(2*sin(y))``, ``1 + 2*cos(2*y) =
    sin(3*y)/sin(y)``), checked as an identity of rational functions of
    ``exp(I*y)``; a rational function ``g(u)`` of the power ``u = b**w(k)``
    whose exponent is multiplied or divided by ``Q``, ``term`` a rational
    function ``R(u)`` with ``R(u) = c*g(u**Q)/g(u)``
    (:func:`mahler_telescoper`: ``1 + u = (1 - u**2)/(1 - u)``).

    To infinity, ``c**N*G(N + 1)`` has a limit ``L`` in three cases:
    the argument ``w`` of the functions tends to 0 (``G ~ (scale*w)**mu``,
    ``mu = e`` for ``sin**e``, ``sinh**e``, 0 for ``cos``, ``cosh``) and ``c
    = Q**mu``; ``u = b**w`` with ``w`` growing, ``|b**w(0)| < 1`` (a
    condition, ``u -> 0``), ``c = 1`` and ``g(0)`` finite and not 0; ``u``
    with ``w`` decreasing (``u -> 1``, ``u - 1 ~ w*log(b)``), ``g ~
    kappa*(u - 1)**mu`` and ``c = Q**mu``. The product is
    ``c**(1 - a)*L/G(a)``: ``sin(x)/x`` for the product of ``cos(x/2**k)``
    from 1, ``1/(1 - x)`` for that of ``1 + x**(2**k)`` from 0, ``(x -
    1)/log(x)`` for that of ``(1 + x**(1/2**k))/2`` from 1. Otherwise
    ``None``. Where ``w`` is 0 (``x = 0`` for ``cos(x/2**k)``) every factor
    is the term at ``w = 0``, 1, and so is the product: that case is given
    when ``L`` is undefined there (``mu != 0``). The value is that of the
    meromorphic function of the parameters: at a value where a factor is
    undefined (``x = pi`` for ``1/cos(x/2**k)``) the product is, the
    closed form need not be.

    A finite product whose closed form has a denominator with the upper
    limit or with a trigonometric function is given where they do not
    vanish, the product unevaluated elsewhere: ``sin(x)/(2**n*sin(x/2**n))``
    for the product of ``cos(x/2**k)`` from 1 to ``n``, where ``sin(x/2**n)
    != 0``. When ``G(a)`` is 0 or undefined the closed form is not used:
    ``u`` at a fixed point of ``u -> u**Q`` from ``a`` on makes the term
    constant, its power for ``n >= a - 1`` (``1 + (-1)**(2**k)`` from 2,
    the case ``x = -1`` of ``1 + x**(2**k)``); otherwise ``None``. The other
    isolated values of the parameters get their cases from
    :func:`with_product_special_values`, through ``product``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo
    >>> from sympy_extras.functions import cos
    >>> from sympy_extras.concrete.products import telescoping_product
    >>> k, x = Symbol('k', integer=True), Symbol('x')
    >>> telescoping_product(cos(x/2**k), (k, 1, oo))
    Piecewise((1, Eq(x, 0)), (sin(x)/x, True))
    >>> telescoping_product(1 + x**(2**k), (k, 0, oo))
    Piecewise((1/(1 - x), Abs(x) < 1), (Product(x**(2**k) + 1, (k, 0, oo)), True))
    >>> n = Symbol('n', integer=True)
    >>> telescoping_product(1 + x**(2**k), (k, 0, n))
    (x**(2**(n + 1)) - 1)/(x - 1)
    >>> telescoping_product(cos(x/2**k), (k, 1, n))
    Piecewise((sin(x)/(2**n*sin(x/2**n)), Ne(sin(x/2**n), 0)), (Product(cos(x/2**k), (k, 1, n)), True))

    References
    ==========

    .. [1] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
       Products*, 7th ed., Academic Press, 2007, section 1.43.
    """
    from sympy_extras.core.logic import and_
    from sympy_extras.core.relational import eq, lt, ne
    from sympy_extras.functions.elementary.complexes import abs_
    from sympy_extras.functions.elementary.hyperbolic import Sinh
    from sympy_extras.functions.elementary.trigonometric import Sin
    from sympy_extras.functions.elementary.exponential import log
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.polytools import Poly, cancel, factor
    from sympy_extras.simplify.powsimp import powsimp
    k, a, n = limits
    if isinstance(a, (NegativeInfinity, Infinity)) or isinstance(n, NegativeInfinity):
        return None
    found = _telescoped(term, k)
    if found is None:
        return None
    Q, Z = found.Q, found.Z

    def G(at: Expr) -> Expr:
        return powsimp(_e(found.G.subs(Z, Integer(Q)**at)), deep=True)
    start = G(a)
    if start == ZERO or start.has(NaN, ComplexInfinity):
        # (1 + x**(2**k) from 2 at x = -1: u = 1 from the start on, a fixed point of u -> u**Q, where g is 0;
        # the term is constant there, the product its power from the start on)
        if found.power is None or found.down or isinstance(n, Infinity):
            return None
        _, b, w1, _ = found.power
        if _e(b**(w1*Integer(Q)**a)) != _e(b**(w1*Integer(Q)**(a + 1))):
            return None
        constant = _e(term._xreplace_evaluated({k: a}))
        if constant.has(NaN, ComplexInfinity):
            return None
        from sympy_extras.core.relational import ge
        return piecewise((constant**(n - a + 1), ge(n, a - 1)), (product_(term, limits), true))
    if not isinstance(n, Infinity):
        value = _tidy(found.c**(n - a + 1)*G(n + 1)/start)
        numerator, denominator = value.as_numer_denom()
        conditions = [ne(d, ZERO) for d in Mul.make_args(denominator)
                      if d.has(*n.free_symbols) or _trig_nodes(d)]
        if any(c is false for c in conditions):
            return None
        conditions = [c for c in conditions if c is not true]
        if not conditions:
            return value
        return piecewise((value, and_(*conditions)), (product_(term, limits), true))
    c = found.c
    if found.trig is not None:
        name, scale, e, w = found.trig
        if not found.down:
            return None
        mu = e*(1 if name in ('sin', 'sinh') else 0)
        if cancel(c - Integer(Q)**mu) != ZERO:
            return None
        # w = A/Z: G(Q**(N + 1)) ~ (scale*A/Q**(N + 1))**mu
        A = cancel(w*Z)
        L = (scale*A)**mu*Integer(Q)**(-mu)
        value = cancel(c**(1 - a))*L/G(a)
        if not A.free_symbols or mu == 0:
            return value
        # (at A = 0 every factor is the term at w = 0, 1 where the product converges: x/sin(x) for the
        # product of 1/cos(x/2**k) has no case there)
        at_zero = _e(term._xreplace_evaluated({node: ZERO if isinstance(node, (Sin, Sinh)) else ONE
                                    for node in _trig_nodes(term)}))
        if at_zero != ONE:
            return value
        return piecewise((ONE, eq(A, ZERO)), (value, true))
    assert found.power is not None
    g, b, w1, U = found.power
    base = b**w1
    if not found.down:
        if cancel(c - ONE) != ZERO:
            return None
        at_zero = cancel(_e(g.subs(U, ZERO)))
        if at_zero.has(NaN, ComplexInfinity) or at_zero == ZERO:
            return None
        value = _tidy(at_zero/G(a))
        condition = lt(abs_(base), ONE)
        if condition is true:
            return value
        if condition is false:
            return None
        return piecewise((value, condition), (product_(term, limits), true))
    top, bottom = g.as_numer_denom()
    mu = 0
    T, B = Poly(top, U), Poly(bottom, U)
    divisor = Poly(U - 1, U)
    while T.degree() > 0 and T.rem(divisor).is_zero:
        T, mu = T.quo(divisor), mu + 1
    while B.degree() > 0 and B.rem(divisor).is_zero:
        B, mu = B.quo(divisor), mu - 1
    kappa = cancel(_e(T.as_expr().subs(U, ONE))/_e(B.as_expr().subs(U, ONE)))
    if cancel(c - Integer(Q)**mu) != ZERO or kappa == ZERO:
        return None
    # u = b**(w1/Q**k): u - 1 ~ w1*log(b)/Q**k
    L = kappa*(w1*log(b))**mu*Integer(Q)**(-mu)
    return _tidy(factor(cancel(c**(1 - a))*L/G(a)))


def _tidy(e: Expr) -> Expr:
    """``e`` with the sign of a negative numerator moved into a
    denominator which is a sum: ``1/(1 - x)`` for ``-1/(x - 1)``."""
    from sympy_extras.core.function import expand
    numerator, denominator = e.as_numer_denom()
    if isinstance(denominator, Add) and numerator.could_extract_minus_sign():
        return (-numerator)/expand(-denominator)
    return e
