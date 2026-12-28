"""Indefinite summation of rational functions: Abramov's decomposition
`f = \\Delta g + h` with a remainder `h` of minimal denominator.

For a rational function `f(k)` the denominator is factored and its
irreducible factors are grouped into *shift classes* (`q_2(k) = q_1(k +
j)` for an integer `j`). A partial fraction term `c(k)/q(k + j)^m` with
`j > 0` differs from `c(k - j)/q(k)^m` by a difference `\\Delta g` with
`g = \\sum_{i=0}^{j-1} c(k - j + i)/q(k + i)^m`, so every class is moved to
a single representative; the polynomial part is summed by Faulhaber's
formula. What remains, `h`, has a denominator whose factors are pairwise
shift-inequivalent, and `f` has a rational indefinite sum exactly when
`h = 0` (Abramov). When `h \\ne 0` the sum of `h` is not rational: SymPy
writes it with polygamma functions when the poles are simple.

The module works on the expressions of the core
(:mod:`sympy_extras.core`) and imports no SymPy: the polynomials, the
factorisation, the partial fractions and the summation of the remainder
are those of the core; only the isolated values of the parameters go
through SymPy at the call (:func:`~sympy_extras.concrete.karr._with_special_values`).

SymPy's ``summation`` sums rational functions through partial fractions
and polygamma functions but does not separate the rational part; Karr's
algorithm (:mod:`sympy_extras.concrete.karr`) decides rational summability
in a ΠΣ-field without producing the remainder.

With ``sign=-1`` the decomposition is the one of the alternating summand
`(-1)^k f`: `f = -g(k + 1) - g(k) + h`, the class moved with the factor
`(-1)^j` and the polynomial part solved coefficient by coefficient.

:func:`polygamma_sum`, a method of ``Sum.doit``
(:mod:`~sympy_extras.concrete._sum_methods`), sums the remainder over the
poles `r` of its full partial fraction decomposition [Bronstein]_, whose
roots it writes in radicals: `\\sum_{k \\ge a} 1/(k - r)` is `-\\psi(a - r)`
regularised, the higher orders `\\psi^{(m-1)}` and, for the alternating sums,
`(\\psi((z + 1)/2) - \\psi(z/2))/2` at `z = a - r` [DLMF]_ 5.15, 25.11. Two
poles whose sum is an integer are reflected, `\\psi(1 - z) - \\psi(z) = \\pi
\\cot(\\pi z)` [DLMF]_ 5.5.4 and its derivatives 5.15.6 (`\\pi \\csc(\\pi z)`
for the alternating sums), after a shift of the argument by
`\\psi(z + 1) = \\psi(z) + 1/z`; the sums over all the integers are the
sums of `\\pi \\cot(\\pi z)` at the poles, as in the residue method [Residues]_.

References
==========

.. [Abramov] S. A. Abramov, The rational component of the solution of a
   first-order linear recurrence relation with a rational right side,
   USSR Computational Mathematics and Mathematical Physics 15 (1975).
.. [Paule] P. Paule, Greatest factorial factorization and symbolic
   summation, Journal of Symbolic Computation 20 (1995).
.. [Bronstein] M. Bronstein, B. Salvy, Full partial fraction decomposition
   of rational functions, Proceedings ISSAC '93, ACM Press, 1993.
.. [DLMF] NIST Digital Library of Mathematical Functions, chapters 5
   (gamma function) and 25 (zeta and related functions), https://dlmf.nist.gov.
.. [Residues] D. S. Mitrinović, J. D. Kečkić, The Cauchy Method of
   Residues, Reidel, 1984 (sums of series by the residues of
   `\\pi \\cot(\\pi z) f(z)`).
"""
from __future__ import annotations

import math
from typing import Final, NamedTuple, Optional, Sequence

import mpmath

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import (ComplexInfinity, I, ImaginaryUnit, Infinity, Integer, NaN, NegativeInfinity,
                                       Rational, oo, pi)
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.partfrac import apart
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel, factor, factor_list

from .expr_with_limits import Sum
from .karr import SumPoint, _with_special_values
from .summations import summation

__all__ = ['abramov_decomposition', 'polygamma_sum', 'rational_sum', 'residue_sum', 'RationalDecomposition']

ZERO = Integer(0)


def _e(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError('an expression is expected, not %s' % (b,))
    return b


class RationalDecomposition:
    """``f = g(k + 1) - g(k) + h`` with ``h`` of minimal denominator
    (immutable); ``f = -g(k + 1) - g(k) + h`` for the alternating sums
    (:func:`abramov_decomposition` with ``sign=-1``).

    Attributes
    ==========

    g : Expr
        The rational part of the sum.
    h : Expr
        The remainder, ``0`` exactly when ``f`` has a rational sum.
    """

    __slots__ = ('_g', '_h')

    def __init__(self, g: Expr, h: Expr) -> None:
        self._g = g
        self._h = h

    @property
    def g(self) -> Expr:
        return self._g

    @property
    def h(self) -> Expr:
        return self._h

    @property
    def summable(self) -> bool:
        return self._h == ZERO

    def __repr__(self) -> str:
        return "RationalDecomposition(%s, %s)" % (self._g, self._h)


def _shift(q1: Poly, q2: Poly, k: Symbol) -> Optional[int]:
    """``j`` with ``q2(k) == q1(k + j)`` for monic polynomials of the same
    degree, or ``None``."""
    if q1.degree() != q2.degree() or q1.degree() == 0:
        return None
    d = q1.degree()
    c1 = q1.all_coeffs()[1]
    c2 = q2.all_coeffs()[1]
    # the coefficient of k**(d-1) of q1(k + j) is c1 + d*j
    j = cancel(mul(add(c2, -c1), pow(Integer(d), Integer(-1))))
    if not isinstance(j, Integer):
        return None
    if add(_e(q1.as_expr().subs(k, add(k, j))), -q2.as_expr()).expand() == ZERO:
        return j.p
    return None


def _alternating_antidifference(p: Poly, k: Symbol) -> Expr:
    """The polynomial ``g`` with ``-g(k + 1) - g(k) = p(k)``: its
    coefficients from the top, ``g_m = -(p_m + sum_{l > m} binomial(l,
    m)*g_l)/2`` (the operator is invertible on the polynomials of each
    degree)."""
    from sympy_extras.functions.combinatorial.factorials import binomial
    coefficients = list(reversed(p.all_coeffs()))     # the constant first
    d = len(coefficients) - 1
    g: list[Expr] = [ZERO] * (d + 1)
    for m in range(d, -1, -1):
        total = coefficients[m]
        for l in range(m + 1, d + 1):
            total = add(total, mul(binomial(Integer(l), Integer(m)), g[l]))
        g[m] = cancel(mul(Integer(-1), total, pow(Integer(2), Integer(-1))))
    return add(*[mul(c, pow(k, Integer(m))) for m, c in enumerate(g)])


def abramov_decomposition(f: ExprLike, k: Symbol, sign: int = 1) -> RationalDecomposition:
    """Abramov's decomposition of a rational function of ``k``.

    With ``sign = -1`` the decomposition of the alternating summand
    ``(-1)**k*f``: ``f = -g(k + 1) - g(k) + h``, so that ``(-1)**k*f`` is
    the difference of ``(-1)**k*g`` plus ``(-1)**k*h``; a term
    ``c(k)/q(k + j)**m`` moves to ``(-1)**j*c(k - j)/q(k)**m``. In both
    cases ``sum_{k=a}^{b} sign**k*f = sign**(b + 1)*g(b + 1) - sign**a*g(a)
    + sum_{k=a}^{b} sign**k*h``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.concrete.rational import abramov_decomposition
    >>> k = Symbol('k')
    >>> abramov_decomposition(1/(k*(k + 1)), k)
    RationalDecomposition(-1/k, 0)
    >>> abramov_decomposition(1/k, k)
    RationalDecomposition(0, 1/k)
    >>> abramov_decomposition((2*k + 1)/(k**2*(k + 1)**2), k)
    RationalDecomposition(-1/k**2, 0)
    >>> abramov_decomposition((2*k + 1)/(k*(k + 1)), k, sign=-1)
    RationalDecomposition(-1/k, 0)
    >>> abramov_decomposition(k, k, sign=-1)
    RationalDecomposition(1/4 - k/2, 0)
    """
    if sign not in (1, -1):
        raise ValueError('the sign is 1 or -1, not %s' % (sign,))
    expression = cancel(to_expr(f))
    if expression.is_rational_function(k) is not True:
        raise ValueError("%s is not a rational function of %s" % (expression, k))
    numerator, denominator = expression.as_numer_denom()
    try:
        num, den = Poly(numerator, k), Poly(denominator, k)
    except BasePolynomialError:
        raise ValueError("%s is not a rational function of %s" % (expression, k))
    quotient, remainder = num.div(den)
    g: Expr = ZERO
    # the polynomial part: sum_{i=0}^{k-1} quotient(i), or the polynomial
    # g with -g(k + 1) - g(k) = quotient(k) for the alternating sums
    if not quotient.is_zero and sign == -1:
        g = _alternating_antidifference(quotient, k)
    elif not quotient.is_zero:
        i = Dummy('i', integer=True)
        summed = summation(_e(quotient.as_expr().subs(k, i)), (i, ZERO, add(k, Integer(-1))))
        if isinstance(summed, Sum):
            raise ValueError("the polynomial part could not be summed")
        g = add(g, summed)
    if remainder.is_zero:
        return RationalDecomposition(cancel(g), ZERO)
    # the shift classes of the irreducible factors of the denominator
    _, factors = factor_list(den.as_expr(), k)
    monic: list[Poly] = [Poly(fac, k).monic() for fac, _ in factors]
    classes: list[list[tuple[Poly, int]]] = []   # (factor, shift from the representative)
    for factor_poly in monic:
        placed = False
        for group in classes:
            j = _shift(group[0][0], factor_poly, k)
            if j is not None:
                group.append((factor_poly, j))
                placed = True
                break
        if not placed:
            classes.append([(factor_poly, 0)])
    # partial fractions of the proper part
    proper = mul(remainder.as_expr(), pow(den.as_expr(), Integer(-1)))
    h_terms: list[Expr] = []
    for c, q, m in _partial_terms(proper, k):
        q_poly = Poly(q, k).monic()
        scale = Poly(q, k).LC()
        c_ = mul(c, pow(scale, Integer(-m)))
        # the class and the shift of this factor
        found: Optional[tuple[list[tuple[Poly, int]], int]] = None
        for group in classes:
            for member, j in group:
                if add(member.as_expr(), -q_poly.as_expr()).expand() == ZERO:
                    found = (group, j)
                    break
            if found is not None:
                break
        if found is None:
            h_terms.append(mul(c_, pow(q_poly.as_expr(), Integer(-m))))
            continue
        group, shift = found
        representative = group[0][0]
        # the leftmost member of the class is the target denominator
        least = min(j for _, j in group)
        offset = shift - least
        target = _e(representative.as_expr().subs(k, add(k, Integer(least))))
        if offset == 0:
            h_terms.append(mul(c_, pow(target, Integer(-m))))
            continue
        # c(k)/q(k + offset)^m = sign^offset*c(k - offset)/q(k)^m + sign*G(k + 1) - G(k), with
        # G(k) = sum_{i=0}^{offset-1} sign^(offset - i)*c(k - offset + i)/q(k + i)^m
        h_terms.append(mul(Integer(sign**offset), _e(c_.subs(k, add(k, Integer(-offset)))), pow(target, Integer(-m))))
        g = add(g, *[mul(Integer(sign**(offset - i)), _e(c_.subs(k, add(k, Integer(i - offset)))),
                         pow(_e(target.subs(k, add(k, Integer(i)))), Integer(-m))) for i in range(offset)])
    h = cancel(add(*h_terms)) if h_terms else ZERO
    return RationalDecomposition(cancel(g), h)


def _partial_terms(proper: Expr, k: Symbol) -> list[tuple[Expr, Expr, int]]:
    """``(c(k), q(k), m)`` for the terms ``c/q**m`` of the partial fraction
    expansion of a proper rational function over the rationals."""
    result: list[tuple[Expr, Expr, int]] = []
    expanded = apart(proper, k, full=False)
    for term in (expanded.args if isinstance(expanded, Add) else (expanded,)):
        c: Expr = Integer(1)
        q: Optional[Expr] = None
        m = 1
        for factor_ in (term.args if isinstance(term, Mul) else (term,)):
            factor_e = _e(factor_)
            if (isinstance(factor_e, Pow) and isinstance(factor_e.exp, Integer) and factor_e.exp.p < 0
                    and factor_e.base.has(k)):
                q = factor_e.base
                m = -factor_e.exp.p
            elif factor_e.has(k) and factor_e.is_polynomial(k) is not True:
                inner = factor_e.as_numer_denom()
                q = inner[1]
                c = mul(c, inner[0])
            else:
                c = mul(c, factor_e)
        if q is None:
            continue
        result.append((c, q, m))
    return result


def rational_sum(f: ExprLike, limits: Sequence[ExprLike], special_values: bool = True) -> Expr:
    """``sum_{k=lo}^{hi} f`` for a rational function: the rational part in
    closed form and the remainder summed by the summation of the core
    (polygamma functions) or left as a ``Sum``.

    With ``special_values`` (the default) the isolated values of the
    parameters of ``f`` at which the sum is undefined get cases of their
    own, the sum computed again there
    (:func:`~sympy_extras.concrete.karr_sympy.with_sum_special_values`). Where
    two poles of ``f`` merge (``k = -a`` and ``k = -b`` at ``a = b``) the
    partial fractions of the generic sum have the difference of the
    poles, a factor of the resultant of the factors of the denominator,
    in their denominators, so that these points are found among the
    zeros of the denominators of the value; the generic value, a
    continuous function of the parameters wherever it is defined, needs
    no other case. A point where a pole of ``f`` falls on an integer of
    the range (``a = 0`` below, the term ``1/0`` at ``k = 0``) gets none.

    Examples
    ========

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.concrete.rational import rational_sum
    >>> k, n, a, b = symbols('k n a b')
    >>> rational_sum(1/(k*(k + 1)), (k, 1, n))
    n/(n + 1)
    >>> rational_sum(1/(k*(k + 2)), (k, 1, n))
    n*(3*n + 5)/(4*(n + 1)*(n + 2))
    >>> s = rational_sum(1/((k + a)*(k + b)), (k, 0, n))
    >>> s.args[0].cond
    Eq(a, b)
    >>> s.subs({a: 1, b: 1, n: 2}).evalf(6)     # 1 + 1/4 + 1/9 = 49/36
    1.36111
    """
    if len(limits) != 3:
        raise ValueError('the limits are (k, lower, upper)')
    k_, lo, hi = (to_expr(e) for e in limits)
    if not isinstance(k_, Symbol):
        raise TypeError('the index of summation must be a symbol, not %s' % (k_,))
    k = k_
    f_ = to_expr(f)
    decomposition = abramov_decomposition(f_, k)
    g, h = decomposition.g, decomposition.h
    total = add(_e(g.subs(k, add(hi, Integer(1)))), -_e(g.subs(k, lo)))
    if h != ZERO:
        total = add(total, summation(h, (k, lo, hi), special_values=False))
    value = factor(cancel(total)) if total.is_rational_function() is True else total
    if not special_values:
        return value

    def at_point(point: SumPoint) -> Optional[Expr]:
        return rational_sum(f_.xreplace(point), (k, lo, hi))

    return _with_special_values(value, f_, [k], [lo, hi], at_point)


# ---------------------------------------------------------------------------
# sums of rational functions by the polygamma functions of their poles


class _Pole(NamedTuple):
    """A term ``coefficient/(k - root)**order`` of the partial fractions."""
    coefficient: Expr
    root: Expr
    order: int


class _Family(NamedTuple):
    """The terms ``coefficient/(k - root)**order`` over the roots of
    ``polynomial`` in ``variable`` (``coefficient`` and ``root`` are
    written in ``variable``), whose roots are not written in radicals."""
    polynomial: Expr
    variable: Symbol
    coefficient: Expr
    root: Expr
    order: int


def _alternating_parts(f: Expr, k: Symbol) -> Optional[list[tuple[int, Expr]]]:
    """The summand as ``sum s**k*r(k)`` over ``s = 1`` and ``s = -1``, ``r``
    rational functions of ``k``: the factors ``(-1)**(c*k + d)`` of the
    terms, ``c`` an integer, gathered; ``None`` for another summand."""
    found: dict[int, list[Expr]] = {}
    for term in Add.make_args(f):
        sign = 1
        rest: list[Expr] = []
        for factor_ in Mul.make_args(term):
            if isinstance(factor_, Pow) and factor_.base == Integer(-1) and factor_.exp.has(k):
                slope = factor_.exp.diff(k)
                if not isinstance(slope, Integer):
                    return None
                constant = add(factor_.exp, mul(Integer(-1), slope, k)).expand()
                if constant.has(k):
                    return None
                if slope.p % 2:
                    sign = -sign
                rest.append(pow(Integer(-1), constant))
            else:
                rest.append(factor_)
        found.setdefault(sign, []).append(mul(*rest))
    parts: list[tuple[int, Expr]] = []
    for sign in sorted(found, reverse=True):
        r = add(*found[sign])
        if r.is_rational_function(k) is not True:
            return None
        parts.append((sign, r))
    return parts


def _simple_fraction(term: Expr, k: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """``(c, r, m)`` with ``term = c/(k - r)**m``, ``c`` and ``r`` free of
    ``k``; ``None`` for another term."""
    numerator, denominator = term.as_numer_denom()
    if numerator.has(k):
        return None
    constant, moving = denominator.as_independent(k, as_Add=False)
    base, exponent = moving.as_base_exp()
    if not isinstance(exponent, Integer) or exponent.p < 1:
        return None
    slope = base.diff(k)
    if slope.has(k) or slope == ZERO:
        return None
    root = mul(Integer(-1), add(base, mul(Integer(-1), slope, k)), pow(slope, Integer(-1))).expand()
    if root.has(k):
        return None
    return mul(numerator, pow(mul(constant, pow(slope, exponent)), Integer(-1))), root, exponent.p


def _tidy(e: Expr) -> Expr:
    """``e`` expanded, its denominators rationalised (radicals and ``I``);
    a rational function of the parameters cancelled."""
    from sympy_extras.simplify.radsimp import radsimp
    expanded = e.expand()
    if expanded.free_symbols:
        return cancel(expanded) if expanded.is_rational_function() is True else expanded
    if not expanded.has(Pow, ImaginaryUnit):
        return expanded
    return radsimp(expanded).expand()


def _poles(h: Expr, k: Symbol) -> Optional[tuple[list[_Pole], list[_Family]]]:
    """The terms of the full partial fraction decomposition of ``h`` over
    the roots of its denominator: those written in radicals (the
    quadratic factors, the binomials, the cyclotomic and the decomposable
    polynomials; Cardano's and Ferrari's formulas are not taken), and the
    families of the other factors; ``None`` when it is not found."""
    from sympy_extras.polys.polyroots import roots
    from sympy_extras.polys.rootoftools import RootSum
    try:
        expanded = apart(h, k, full=True)
    except (BasePolynomialError, ValueError, NotImplementedError, ArithmeticError):
        return None
    poles: list[_Pole] = []
    families: list[_Family] = []
    for term in Add.make_args(expanded):
        constant, rest = term.as_independent(k, as_Add=False)
        if not isinstance(rest, RootSum):
            simple = _simple_fraction(rest, k)
            if simple is None:
                return None
            c, r, m = simple
            poles.append(_Pole(_tidy(mul(constant, c)), r, m))
            continue
        w = rest.fun.variables[0]
        simple = _simple_fraction(rest.fun.expr, k)
        if simple is None:
            return None
        c, r, m = simple
        polynomial = rest.expr.subs(rest.variable, w)
        found = roots(polynomial, w, cubics=False, quartics=False)
        if not isinstance(found, dict):
            return None
        try:
            degree = Poly(polynomial, w).degree()
        except BasePolynomialError:
            return None
        if sum(found.values()) != degree:
            families.append(_Family(polynomial, w, mul(constant, c), r, m))
            continue
        for value in found:
            poles.append(_Pole(_tidy(mul(constant, c.subs(w, value))), r.subs(w, value).expand(), m))
    return poles, families


def _tail(order: int, z: Expr, alternating: bool) -> Expr:
    """``sum_{l >= 0} s**l/(l + z)**order`` (``s = -1`` when
    ``alternating``, else ``1``) in polygamma functions; for ``s = 1`` and
    the order 1 the regularised value ``-digamma(z)``."""
    from sympy_extras.functions.special.gamma_functions import polygamma
    j = order
    if not alternating:
        if j == 1:
            return mul(Integer(-1), polygamma(ZERO, z))
        return mul(Rational((-1)**j, math.factorial(j - 1)), polygamma(Integer(j - 1), z))
    half = Rational(1, 2)
    return mul(Rational((-1)**j, 2**j*math.factorial(j - 1)),
               add(polygamma(Integer(j - 1), mul(half, z).expand()),
                   mul(Integer(-1), polygamma(Integer(j - 1), mul(half, add(z, Integer(1))).expand()))))


def _whole_line(order: int, z: Expr, alternating: bool) -> Expr:
    """``sum_{k in Z} s**k/(k + z)**order``: ``pi*cot(pi*z)`` (the principal
    value) and ``pi*csc(pi*z)`` for the order 1, and their derivatives
    times ``(-1)**(order - 1)/(order - 1)!``."""
    from sympy_extras.functions.elementary.trigonometric import cot, csc
    t = Dummy('t')
    kernel = csc(mul(pi, t)) if alternating else cot(mul(pi, t))
    for _ in range(order - 1):
        kernel = kernel.diff(t)
    value = mul(Rational((-1)**(order - 1), math.factorial(order - 1)), pi, kernel)
    return value.subs(t, z).expand()


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is zero, proved (a number) or after expansion."""
    from sympy_extras._numeric import proved_zero
    expanded = e.expand()
    if expanded == ZERO:
        return True
    return not expanded.free_symbols and proved_zero(expanded)


def _reflected_pair(c1: Expr, c2: Expr, z: Expr, N: int, order: int, alternating: bool) -> tuple[Expr, Expr, Expr]:
    """``c1*T(z) + c2*T(N - z)``, ``T`` the tail of :func:`_tail`, as
    ``(tails, whole, rational)``: the reflection ``T(z) + kappa*T(1 - z) =
    W(z)`` (:func:`_whole_line`) takes the part of the pair which is
    symmetric under it to ``W``, the shift ``T(w + 1) = mu*T(w) +
    delta(w)`` moves ``N - z`` to ``1 - z`` with the rational terms
    ``delta``; what is antisymmetric stays in polygamma functions (zero
    for a summand symmetric about the centre of the pair)."""
    mu = -1 if alternating else 1
    sign_of_delta = 1 if alternating else -1
    kappa = -(-1)**order if alternating else (-1)**order
    w = add(Integer(1), mul(Integer(-1), z))
    m = N - 1
    eps = 1
    rho: Expr = ZERO
    if m >= 0:
        for l in range(m):
            rho = add(mul(Integer(mu), rho), mul(Integer(sign_of_delta), pow(add(w, Integer(l)), Integer(-order))))
            eps *= mu
    else:
        for l in range(0, m, -1):
            rho = mul(Integer(mu), add(rho, mul(Integer(-sign_of_delta),
                                                pow(add(w, Integer(l - 1)), Integer(-order)))))
            eps *= mu
    ke = Integer(kappa*eps)
    half = Rational(1, 2)
    alpha = mul(half, add(c1, mul(Integer(-1), ke, c2))).expand()
    beta = mul(half, add(c1, mul(ke, c2))).expand()
    tails: Expr = ZERO
    if not _is_zero(alpha):
        other = add(Integer(N), mul(Integer(-1), z)).expand()
        tails = add(mul(alpha, _tail(order, z, alternating)),
                    mul(Integer(-1), alpha, ke, _tail(order, other, alternating)))
    whole = ZERO if _is_zero(beta) else mul(beta, _whole_line(order, z, alternating))
    rational = mul(add(c2, mul(alpha, ke)), rho)
    return tails, whole, rational


def _complex_argument(node: Basic) -> bool:
    """Whether ``node`` is a cotangent or a cosecant of a number with a
    real and an imaginary part."""
    from sympy_extras.functions.elementary.trigonometric import Cot, Csc
    if not isinstance(node, (Cot, Csc)):
        return False
    argument = node.args[0]
    if not isinstance(argument, Expr) or argument.free_symbols:
        return False
    x, y = argument.as_real_imag()
    return not _is_zero(x) and not _is_zero(y)


def _real_and_imaginary(node: Basic) -> Basic:
    """``cot(x + I*y) = (sin(2*x) - I*sinh(2*y))/(cosh(2*y) - cos(2*x))``,
    ``csc(x + I*y) = 2*(sin(x)*cosh(y) - I*cos(x)*sinh(y))/(cosh(2*y) -
    cos(2*x))``."""
    from sympy_extras.functions.elementary.hyperbolic import cosh, sinh
    from sympy_extras.functions.elementary.trigonometric import Cot, cos, sin
    argument = _e(node.args[0])
    x, y = argument.as_real_imag()
    two = Integer(2)
    denominator = add(cosh(mul(two, y)), mul(Integer(-1), cos(mul(two, x))))
    if isinstance(node, Cot):
        numerator = add(sin(mul(two, x)), mul(Integer(-1), I, sinh(mul(two, y))))
    else:
        numerator = mul(two, add(mul(sin(x), cosh(y)), mul(Integer(-1), I, cos(x), sinh(y))))
    return mul(numerator, pow(denominator, Integer(-1)))


def _real_form(e: Expr) -> Expr:
    """``e``, a real number, written by its real part (the cotangents and
    cosecants of complex arguments by the sines, cosines, hyperbolic sines
    and cosines of their real and imaginary parts), as one fraction;
    ``e`` when its imaginary part is not proved zero."""
    from sympy_extras.core.exprtools import factor_terms
    from sympy_extras.polys.rationaltools import together
    if not e.has(ImaginaryUnit):
        return e
    replaced = _e(e.replace(_complex_argument, _real_and_imaginary))
    real_part, imaginary_part = replaced.as_real_imag()
    if not _is_zero(imaginary_part) or real_part.has(ImaginaryUnit):
        return e
    return factor_terms(together(real_part))


#: the rational terms a pair of poles may leave when it is reflected: far
#: from its centre the pair stays in polygamma functions (the sum of
#: 1/(k**2 + 1) from k = 1000 took 15 s, that from k = 10**5 had no end)
_REFLECTED_TERMS: Final = 100


def _start_terms(poles: list[_Pole], a: Expr, alternating: bool, real: bool) -> Expr:
    """``sum_{k >= a} s**k*sum c/(k - r)**m`` over the poles: ``s**a`` times
    the tails at ``a - r``; for an integer ``a`` the pairs of poles whose
    sum is an integer reflected (:func:`_reflected_pair`), the
    trigonometric part written in real functions when ``real``."""
    scale = pow(Integer(-1), a) if alternating else Integer(1)
    by_root: list[tuple[Expr, dict[int, Expr]]] = []
    for pole in poles:
        for root, coefficients in by_root:
            if root == pole.root:
                coefficients[pole.order] = add(coefficients.get(pole.order, ZERO), pole.coefficient)
                break
        else:
            by_root.append((pole.root, {pole.order: pole.coefficient}))
    paired = [False]*len(by_root)
    tails: list[Expr] = []
    wholes: list[Expr] = []
    rationals: list[Expr] = []
    if isinstance(a, Integer):
        for first in range(len(by_root)):
            if paired[first]:
                continue
            r1, c1 = by_root[first]
            for second in range(first + 1, len(by_root)):
                if paired[second]:
                    continue
                r2, c2 = by_root[second]
                centre = add(r1, r2).expand()
                if not isinstance(centre, Integer) or abs(2*a.p - centre.p - 1) > _REFLECTED_TERMS:
                    continue
                paired[first] = paired[second] = True
                z = add(a, mul(Integer(-1), r1)).expand()
                for order in sorted(set(c1) | set(c2)):
                    t, w, q = _reflected_pair(mul(scale, c1.get(order, ZERO)), mul(scale, c2.get(order, ZERO)),
                                              z, 2*a.p - centre.p, order, alternating)
                    tails.append(t)
                    wholes.append(w)
                    rationals.append(q)
                break
    for index, (root, coefficients) in enumerate(by_root):
        if paired[index]:
            continue
        z = add(a, mul(Integer(-1), root)).expand()
        for order, c in sorted(coefficients.items()):
            tails.append(mul(scale, c, _tail(order, z, alternating)))
    whole = add(*wholes)
    if real:
        whole = _real_form(whole)
    return add(_tidy(add(*rationals)), whole, *tails)


def _signed_sum(sign: int, r: Expr, k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """``sum_{k=a}^{b} sign**k*r(k)`` for a rational function ``r`` by
    Abramov's decomposition and the polygamma functions of the poles of
    its remainder, ``None`` when it does not apply."""
    from sympy_extras.core.function import Lambda
    from sympy_extras.polys.rootoftools import RootSum
    alternating = sign == -1
    if isinstance(a, NegativeInfinity) and not isinstance(b, Infinity):
        r, a, b = r.subs(k, mul(Integer(-1), k)), mul(Integer(-1), b), oo
    whole_line = isinstance(a, NegativeInfinity)
    infinite = isinstance(b, Infinity)
    if not infinite and not (a.free_symbols or b.free_symbols):
        return None     # a number of terms: they are added
    r = cancel(r)
    numerator, denominator = r.as_numer_denom()
    if infinite and not denominator.has(k):
        return None
    try:
        excess = Poly(denominator, k).degree() - Poly(numerator, k).degree()
    except BasePolynomialError:
        return None
    if infinite and excess < (1 if alternating else 2):
        return None     # divergent
    try:
        decomposition = abramov_decomposition(r, k, sign)
    except (ValueError, BasePolynomialError, NotImplementedError, ArithmeticError):
        return None
    g, h = decomposition.g, decomposition.h
    s = Integer(sign)
    value: Expr = ZERO
    if not whole_line:
        value = mul(Integer(-1), pow(s, a), g.subs(k, a))
        if not infinite:
            value = add(value, mul(pow(s, add(b, Integer(1))), g.subs(k, add(b, Integer(1)))))
    if h == ZERO:
        return value
    found = _poles(h, k)
    if found is None:
        return None
    poles, families = found
    for pole in poles:
        if isinstance(pole.root, Integer) and (whole_line or (isinstance(a, Integer) and pole.root.p >= a.p)):
            return None     # a term 1/0
    if whole_line:
        terms = [mul(pole.coefficient, _whole_line(pole.order, mul(Integer(-1), pole.root), alternating))
                 for pole in poles]
        for family in families:
            body = mul(family.coefficient, _whole_line(family.order, mul(Integer(-1), family.root), alternating))
            terms.append(RootSum(family.polynomial, Lambda(family.variable, body), family.variable))
        whole = add(*terms)
        return add(value, _real_form(whole) if _real_summand(r, k) else whole)
    value = add(value, _start_terms(poles, a, alternating, _real_summand(r, k)))
    scale = pow(s, a)
    for family in families:
        body = mul(scale, family.coefficient,
                   _tail(family.order, add(a, mul(Integer(-1), family.root)), alternating))
        value = add(value, RootSum(family.polynomial, Lambda(family.variable, body), family.variable))
    if infinite:
        return value
    # the terms after b: sum_{k > b} = s**(b + 1)*tail(b + 1 - r)
    after = add(b, Integer(1))
    end_scale = mul(Integer(-1), pow(s, after))
    for pole in poles:
        value = add(value, mul(end_scale, pole.coefficient,
                               _tail(pole.order, add(after, mul(Integer(-1), pole.root)).expand(), alternating)))
    for family in families:
        body = mul(end_scale, family.coefficient, _tail(family.order, add(after, mul(Integer(-1), family.root)),
                                                         alternating))
        value = add(value, RootSum(family.polynomial, Lambda(family.variable, body), family.variable))
    return value


def _real_summand(r: Expr, k: Symbol) -> bool:
    """Whether ``r`` is a rational function of ``k`` alone with real
    coefficients (its sums are real)."""
    return r.free_symbols == {k} and not r.has(ImaginaryUnit)


def polygamma_sum(f: Expr, k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """``sum_{k=a}^{b} f`` for a rational function ``f`` of ``k``, or
    ``(-1)**k`` times one, in the polygamma functions of its poles (a
    method of :mod:`~sympy_extras.concrete._sum_methods`), ``None`` when
    it does not apply or its value is not confirmed numerically.

    The rational part is split off by Abramov's decomposition
    (:func:`abramov_decomposition`, with ``sign=-1`` for the alternating
    sums); each pole ``r`` of order ``m`` of the remainder with the
    coefficient ``c`` gives ``c*T(a - r) - c*s**(b - a + 1)*T(b + 1 - r)``,
    ``T(z) = sum_{l >= 0} s**l/(l + z)**m`` (``-digamma(z)`` for ``m = 1``
    and ``s = 1``; ``s = -1`` for the alternating sums, with digamma at
    ``z/2`` and ``(z + 1)/2``). When the lower end is an integer the poles
    whose sum is an integer (the conjugate poles of the real part 0 or
    1/2, the opposite poles of an even summand) are reflected: the part of
    the pair symmetric under ``z -> 1 - z`` is ``pi*cot(pi*z)`` (``pi*csc``
    for the alternating sums, and their derivatives for the higher
    orders), written in real functions (``coth``, ``tanh``; ``sin``,
    ``sinh``, ``cos``, ``cosh`` of the real and imaginary parts) for a real
    summand without parameters. The roots are written in radicals (not by
    Cardano's or Ferrari's formulas); the other factors keep the sum over
    their roots (``RootSum``). The sums over the whole line are the sums of
    ``pi*cot(pi*z)`` over the poles; those from ``-oo`` are reflected to
    ``oo``.

    The infinite sums need the denominator two degrees above the numerator
    (one for the alternating sums); a sum of a number of terms is left to
    the direct summation. The value is generic in the parameters (the
    isolated values at which it is undefined get their cases in
    :func:`~sympy_extras.concrete.summations.eval_sum`), and it is
    compared with the sum (mpmath's ``nsum``, the terms added for a
    symbolic end) at real and complex values of the parameters: a value
    which is not confirmed is not returned (when
    ``settings.numerical_checks`` is on, as by default).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol, oo
    >>> from sympy_extras.concrete.rational import polygamma_sum
    >>> k, n = Symbol('k'), Symbol('n')
    >>> polygamma_sum(1/(k**2 + k + 1), k, Integer(0), oo)
    sqrt(3)*pi*tanh(sqrt(3)*pi/2)/3
    >>> polygamma_sum((-1)**k/(k**2 + 1), k, Integer(0), oo)
    pi/(2*sinh(pi)) + 1/2
    >>> polygamma_sum(1/(k**2 + 1), k, Integer(0), n)
    -I*polygamma(0, n + 1 - I)/2 + I*polygamma(0, n + 1 + I)/2 + 1/2 + pi*coth(pi)/2
    """
    if isinstance(a, Infinity) or isinstance(b, NegativeInfinity) or f.has(ComplexInfinity, NaN):
        return None
    parts = _alternating_parts(f, k)
    if parts is None or not any(r.as_numer_denom()[1].has(k) for _, r in parts):
        return None     # (the sums of polynomials are SymPy's)
    total: Expr = ZERO
    for sign, r in parts:
        value = _signed_sum(sign, r, k, a, b)
        if value is None:
            return None
        total = add(total, value)
    from sympy_extras.settings import settings
    if settings.numerical_checks and not _confirmed(total, f, k, a, b):
        return None
    return total


def residue_sum(f: Expr, k: Symbol, a: Expr, b: Expr) -> Optional[Expr]:
    """SymPy's residue method
    (:func:`~sympy_extras.concrete.summations.eval_sum_residue`) for the
    sum of ``f`` over ``(k, a, b)``, its value written in real functions
    for a real summand when it has ``I`` or ``CRootOf`` (the cotangents of
    the complex poles of ``1/(k**4 + 1)`` were left complex,
    ``tan(sqrt(2)*pi*(1 - I)/2)``, and the poles of ``1/(k**6 + 1)``
    ``CRootOf``): the value of :func:`polygamma_sum`, taken when it has no
    polygamma function, ``RootSum`` or ``I``. When that value has the
    sines and cosines of complex poles, the residues (slow at such poles)
    are not computed; the other values of SymPy's method are kept.

    Examples
    ========

    >>> from sympy_extras.core import Symbol, oo, Integer
    >>> from sympy_extras.concrete.rational import residue_sum
    >>> k = Symbol('k')
    >>> residue_sum(1/(k**4 + 4), k, Integer(0), oo)
    1/8 + pi*coth(pi)/8
    >>> residue_sum(1/(k**4 + 1), k, Integer(1), oo)
    -1/2 + sqrt(2)*pi*(sin(sqrt(2)*pi) + sinh(sqrt(2)*pi))/(4*(-cos(sqrt(2)*pi) + cosh(sqrt(2)*pi)))
    """
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin
    from sympy_extras.functions.special.gamma_functions import PolyGamma
    from sympy_extras.polys.complexrootof import ComplexRootOf
    from sympy_extras.polys.rootoftools import RootSum
    from .summations import eval_sum_residue
    real = not f.has(ImaginaryUnit) and f.free_symbols == {k} \
        and (isinstance(a, NegativeInfinity) or isinstance(b, Infinity))
    reflected: Optional[Expr] = None
    if real:
        reflected = polygamma_sum(f, k, a, b)
        if reflected is not None and reflected.has(ImaginaryUnit, PolyGamma, RootSum):
            reflected = None
        if reflected is not None and reflected.has(Sin, Cos):
            return reflected
    value = eval_sum_residue(f, (k, a, b))
    if value is not None and reflected is not None and value.has(ImaginaryUnit, ComplexRootOf):
        return reflected
    return value


# -- the numerical confirmation


def _coefficients(e: Expr, k: Symbol) -> Optional[list[Expr]]:
    """The coefficients of the polynomial ``e`` in ``k``, the constant
    first; ``None`` when it is not one."""
    by: dict[int, list[Expr]] = {}
    for term in Add.make_args(e.expand()):
        coefficient, exponent = term.as_coeff_exponent(k)
        if coefficient.has(k) or not isinstance(exponent, Integer) or exponent.p < 0:
            return None
        by.setdefault(exponent.p, []).append(coefficient)
    top = max(by) if by else 0
    return [add(*by.get(j, [])) for j in range(top + 1)]


def _numerical_sum(f: Expr, k: Symbol, low: Expr, high: Expr, prec: int) -> Optional[complex]:
    """The sum of ``f`` (without parameters) over an infinite range by
    mpmath's ``nsum``, the terms evaluated by Horner's rule from the
    coefficients; ``None`` when it is not found."""
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core._precision import working_precision
    parts = _alternating_parts(f, k)
    if parts is None:
        return None
    numeric: list[tuple[int, list[mpmath.mpc], list[mpmath.mpc]]] = []
    for sign, r in parts:
        numerator, denominator = r.as_numer_denom()
        found: list[list[mpmath.mpc]] = []
        for polynomial in (numerator, denominator):
            coefficients = _coefficients(polynomial, k)
            if coefficients is None:
                return None
            values: list[mpmath.mpc] = []
            for c in coefficients:
                v = numeric_value(c, prec)
                if v is None:
                    return None
                values.append(v)
            found.append(values)
        numeric.append((sign, found[0], found[1]))

    def horner(c: list[mpmath.mpc], x: mpmath.mpf) -> mpmath.mpc:
        total = mpmath.mpc(0)
        for v in reversed(c):
            total = total*x + v
        return total

    def term(sign: int, p: list[mpmath.mpc], q: list[mpmath.mpc], x: mpmath.mpf) -> mpmath.mpc:
        value = horner(p, x)/horner(q, x)
        return -value if sign == -1 and int(x) % 2 == 1 else value

    lower = mpmath.ninf if isinstance(low, NegativeInfinity) else None
    upper = mpmath.inf if isinstance(high, Infinity) else None
    if lower is None:
        if not isinstance(low, Integer):
            return None
        lower = mpmath.mpf(low.p)
    if upper is None:
        if not isinstance(high, Integer):
            return None
        upper = mpmath.mpf(high.p)
    # (each part on its own: the extrapolation of a sum of an alternating and a
    # monotonic series is wrong in the third digit)
    total = 0j
    try:
        with working_precision(prec):
            for sign, p, q in numeric:
                total += complex(mpmath.nsum(lambda x: term(sign, p, q, x), [lower, upper]))
    except (ZeroDivisionError, ValueError, ArithmeticError):
        return None
    return total


def _sample_points(parameters: list[Symbol]) -> list[dict[Symbol, Expr]]:
    """Values of the parameters, positive, negative and complex as their
    assumptions allow (integers for the integer ones), never integers
    for the others."""
    if not parameters:
        return [{}]
    points: list[dict[Symbol, Expr]] = []
    for kind in ('positive', 'negative', 'complex'):
        point: dict[Symbol, Expr] = {}
        for index, p in enumerate(parameters):
            if kind != 'positive' and (p.is_positive is True or p.is_nonnegative is True):
                break
            if kind == 'complex' and (p.is_real is True or p.is_integer is True or p.is_extended_real is True):
                break
            if kind == 'positive' and (p.is_negative is True or p.is_nonpositive is True):
                point[p] = Integer(-2 - index) if p.is_integer is True else Rational(-17 - 6*index, 13)
                continue
            if p.is_integer is True:
                point[p] = Integer(2 + index) if kind == 'positive' else Integer(-3 - index)
            elif kind == 'positive':
                point[p] = Rational(13 + 6*index, 11)
            elif kind == 'negative':
                point[p] = Rational(-17 - 6*index, 13)
            else:
                point[p] = add(Rational(5 + 2*index, 7), mul(I, Rational(9 + 4*index, 8)))
        else:
            points.append(point)
    return points


def _end_points(ends: list[Symbol], a: Expr, b: Expr, limit: int) -> list[dict[Symbol, Expr]]:
    """Integer values of the symbols of the limits at which the range has
    between one and thirty terms (or a finite lower end), at most
    ``limit``."""
    import itertools
    if not ends:
        return [{}]
    found: list[dict[Symbol, Expr]] = []
    for values in itertools.product((0, 3, 1, 8, 2, 5), repeat=len(ends)):
        point: dict[Symbol, Expr] = {s: Integer(v) for s, v in zip(ends, values)}
        low, high = a.subs(point), b.subs(point)
        if isinstance(high, Infinity) or isinstance(low, NegativeInfinity):
            if isinstance(low, (Integer, NegativeInfinity)) and isinstance(high, (Integer, Infinity)):
                found.append(point)
        elif isinstance(low, Integer) and isinstance(high, Integer) and 0 <= high.p - low.p <= 30:
            found.append(point)
        if len(found) == limit:
            break
    return found


def _confirmed(value: Expr, f: Expr, k: Symbol, a: Expr, b: Expr) -> bool:
    """Whether the closed form ``value`` agrees with the sum at sample
    values of the parameters and the ends, at one of them at least, and
    nowhere disagrees (the terms added, or mpmath's ``nsum``)."""
    from sympy_extras._numeric import reliable_complex
    from sympy_extras.core.sorting import default_sort_key
    ends = sorted({s for s in a.free_symbols | b.free_symbols if isinstance(s, Symbol)}, key=default_sort_key)
    parameters = sorted({s for s in f.free_symbols | value.free_symbols if isinstance(s, Symbol)} - {k} - set(ends),
                        key=default_sort_key)
    confirmed = 0
    points = _sample_points(parameters)
    for point in points:
        for end_point in _end_points(ends, a, b, max(2, 6//len(points))):
            values: dict[Symbol, Expr] = dict(point)
            values.update(end_point)
            low, high = a.subs(values), b.subs(values)
            closed = reliable_complex(value, 20, values)
            if closed is None:
                continue
            term = f.subs(values)
            reference: Optional[complex]
            if isinstance(low, Integer) and isinstance(high, Integer):
                reference = reliable_complex(add(*[term.subs(k, Integer(j)) for j in range(low.p, high.p + 1)]), 20)
            else:
                reference = _numerical_sum(term, k, low, high, 113)
            if reference is None:
                continue
            if abs(closed - reference) > 1e-10*max(1.0, abs(reference)):
                return False
            confirmed += 1
    return confirmed > 0
