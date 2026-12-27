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
from sympy_extras.core.logic import Boolean, and_, true
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational, oo
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol

from .expr_with_limits import LimitLike, Limits, Product, product_
from .gosper import _UPoly

__all__ = ['product', 'product_doit', 'eval_product', 'with_product_special_values', 'infinite_rational_product']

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
        if isinstance(n, Infinity) and not isinstance(a, NegativeInfinity):
            # (the product of a constant to infinity converges where it is 1: (2**(a - b))**oo had no case a = b)
            from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
            conditions = _unit_conditions(term)
            cases = _isolated_points(term, k, a, conditions) if conditions is not None else None
            if isinstance(cases, Piecewise):
                return piecewise(*[(pair.expr, pair.cond) for pair in cases.args[:-1]], (term**(n - a + 1), true))
        return term**(n - a + 1)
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
        if special_values:
            g = with_product_special_values(g, f, (i, a, b))
        f = g
    if deep and not isinstance(f, Piecewise):
        # (a Piecewise with the unevaluated product as its last case: Product((k**2 + a*k)/(k**2 + 1), (k, 1,
        # oo)).doit() evaluated it again and again, a Piecewise nested 200 deep)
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
