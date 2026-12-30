"""Third order linear differential equations solved through second order
ones, and generalized hypergeometric equations of order three.

**Symmetric squares.** The products of two solutions of a second order
equation `w'' + p w' + q w = 0` satisfy its symmetric square, the third
order equation `L_2^{\\circledS 2}`. A monic `L = \\partial^3 + a_2
\\partial^2 + a_1 \\partial + a_0` is a symmetric square exactly when
([vH07]_, (1); [Si85]_, Lemma 3.4)

.. math:: a_2'' + 6 a_0 - 3 a_1' + 2 a_2 (a_2' - a_1 + 2 a_2^2/9) = 0,

and then of `L_2 = \\partial^2 + \\tfrac{a_2}{3}\\partial - \\tfrac14
(\\tfrac{a_2'}{3} - a_1 + \\tfrac29 a_2^2)` ([vH07]_, (2)): `w_1^2, w_1
w_2, w_2^2` is a basis of the solutions of `L` for a basis `w_1, w_2` of
`L_2`. The second order equation is solved by
:func:`~sympy_extras.solvers.linear_ode.dsolve_linear` (rational and
hyperexponential solutions, Kovacic's algorithm, the Bessel, Whittaker
and Gauss hypergeometric equations of
:mod:`~sympy_extras.solvers.special`, and whatever solvers are added to
it).

**Gauge equivalence** (van Hoeij's ReduceOrder 3 -> 2 [vH07]_,
simplifying Singer [Si85]_). An irreducible `L_3` whose solutions are
written through those of second order equations is gauge equivalent to a
symmetric square: an operator `R = b_0 + b_1 \\partial + b_2 \\partial^2`
maps its solutions bijectively onto those of a symmetric square
`L_R`. Then the symmetric square of `L_3` (order six) has an exponential
solution `u` (the value of the invariant quadratic form), with `u^3`
rational once the term `a_2` of `L_3` is removed by the factor
`\\exp(-\\int a_2/3)` (the characters of the possible Galois groups have
trivial cubes, [vH07]_ 2.1), so only the local exponents of the regular
part are searched. With `L` the operator of the solutions of `L_3`
divided by `\\sqrt u`, `1` solves the symmetric square of `L`, and `R`
makes `L_R` a symmetric square exactly when `(b_0, b_1, b_2)` is a point
of the conic ([vH07]_, (3), (4))

.. math:: b_0^2 + c b_1^2 - 2 c b_0 b_2 + c' b_1 b_2 + (c''/2 + a_1 c +
          a_2 c'/2) b_2^2 = 0,

.. math:: c = \\frac{a_0'' + 7 a_0' a_2/3 + a_0 (4 a_2^2/9 + 4 a_1 -
          a_2'/3)}{a_2'' + 6 a_0 - 3 a_1' + 2 a_2 (a_2' - a_1 + 2
          a_2^2/9)},

over `k = \\mathbb{Q}(x)` (or the field of the parameters). Completing
the squares (`b_0 = X + c Z`, `b_1 = Y - c' Z/(2 c)`, `b_2 = Z`) gives
`X^2 + c Y^2 + d Z^2 = 0` with `d = c''/2 + a_1 c + a_2 c'/2 - c^2 -
c'^2/(4 c)`, solved by the lattice method of van Hoeij and Cremona
[vHC06]_ (:func:`conic_point`): the coefficients are made squarefree and
coprime in pairs polynomials `\\alpha_1 X_1^2 + \\alpha_2 X_2^2 +
\\alpha_3 X_3^2`; a square root `t` of `-\\alpha_k/\\alpha_j` modulo each
irreducible factor of `\\alpha_i` gives the linear conditions `X_j \\equiv
t X_k`, under which the form is divisible by `\\alpha_1 \\alpha_2
\\alpha_3`; with the degrees of `X_i` bounded so that the form has a
smaller degree, a nonzero solution of the linear system is a point. When
the degrees of the `\\alpha_i` do not all have the same parity the count
of unknowns exceeds that of the conditions by one, so a point exists;
otherwise the bounds are raised by one and the leading coefficients must
solve the conic `\\sum \\mathrm{lc}(\\alpha_i) v_i^2 = 0` over the
constants (:func:`~sympy_extras.solvers.conics.cone_point` over `\\mathbb{Q}`).
Where a square root (modulo a linear factor, or at infinity) is not
rational, the constants are extended by it (Tsen's theorem: the conic
has a point over `\\bar{\\mathbb{Q}}(x)`), so `L_2` may have algebraic
constants. The inverse `\\tilde R` of the gauge transformation comes
from the linear system `\\tilde R R \\equiv 1` modulo `L` ([vH07]_ 1.2),
`R` is multiplied by a rational function so that the term in
`\\partial^2` of `L_R` is small ([vH07]_ 2.3), and the solutions of `L_3`
are `\\sqrt u \\exp(-\\int a_2/3) \\tilde R(w_a w_b)`, with `w''` replaced
by `-p w' - q w` (so that only the solutions and their first
derivatives occur).

**Generalized hypergeometric equations.** Writing `L` in `\\theta = t
\\partial_t` for a local variable `t = x - c` at a singular point (or `t
= 1/x`), an operator with two terms, `t^m (Q_0(\\theta) + t^k
Q_1(\\theta))` with `\\deg Q_0 = 3`, `\\deg Q_1 = p \\le 3`, is the
equation of `t^{\\rho} {}_pF_2(a; b; \\lambda t^k)` ([DLMF]_ 16.8.3): for
each root `\\rho` of `Q_0`, `b = 1 + (\\rho - \\rho')/k` over the two other
roots, `a = (\\rho - \\sigma)/k` over the roots `\\sigma` of `Q_1`, and
`\\lambda = -\\mathrm{lc}(Q_1) k^{p-3}/\\mathrm{lc}(Q_0)`. This gives
`{}_0F_2`, `{}_1F_2`, `{}_2F_2` and `{}_3F_2` of an argument `\\lambda (x -
c)^k` or `\\lambda x^{-k}`. The three solutions form a basis when no two
roots of `Q_0` differ by a multiple of `k` (a symbolic difference is
generic, as in :mod:`~sympy_extras.solvers.special`); otherwise (a
logarithmic point) the other end of a ``3F2`` is tried, and else nothing
is returned.

Choices (see ``docs/conventions.md``, *Third order linear equations*):
the symmetric square is tried first, so that a basis in products of
solutions of a second order equation (Bessel, ``2F1``, Airy, Kovacic's
Liouvillian functions) is preferred to the generalized hypergeometric
functions (Clausen's ``3F2(2a, 2b, a + b; a + b + 1/2, 2a + 2b; x)`` is
``2F1(a, b; a + b + 1/2; x)**2``); a point of the conic over `k(x)` is
preferred to one with algebraic constants; the solutions are generic in
the parameters (the isolated values where they degenerate are the
business of the callers' cases, as for
:func:`~sympy_extras.solvers.linear_ode.dsolve_linear`).

The module works on the objects of the core and imports no SymPy.

References
==========

.. [Si85] M. F. Singer, Solving homogeneous linear differential equations
   in terms of second order linear differential equations, American
   Journal of Mathematics 107 (1985), 663-696.
.. [vH07] M. van Hoeij, Solving third order linear differential equations
   in terms of second order equations, ISSAC 2007, 355-360.
.. [vHC06] M. van Hoeij, J. Cremona, Solving conics over function fields,
   Journal de Théorie des Nombres de Bordeaux 18 (2006), 595-606.
.. [DLMF] NIST Digital Library of Mathematical Functions, 16.8
   (the differential equation of the generalized hypergeometric
   function).

Examples
========

>>> from sympy_extras.core import Symbol, symbols
>>> from sympy_extras.solvers.third_order import third_order_solutions
>>> x, nu = symbols('x nu')

The symmetric square of Bessel's equation:

>>> third_order_solutions([4*x, 4*x**2 + 1 - 4*nu**2, 3*x, x**2], x)
[besselj(nu, x)**2, besselj(nu, x)*bessely(nu, x), bessely(nu, x)**2]
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product as cartesian
from math import comb
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Function, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import sqrt
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.polytools import factor_list, resultant, sqf_list

from .linear_ode import (_FAILURES, LinearOperator, UPoly, _exp_integral, _factor_list, _independent, _inverse, _normal, _nullspace, _polynomial_gcd, _polynomial_operator,
                         _replaced, _root_multiplicities, dsolve_linear, log_derivative)

__all__ = ['third_order_solutions', 'symmetric_square_root', 'reduce_to_second_order', 'SecondOrderReduction',
           'gauge_image', 'conic_point', 'hypergeometric_third_order']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)


def _sum(terms: Sequence[Expr]) -> Expr:
    return add(*terms) if terms else _ZERO


def _product(factors: Sequence[Expr]) -> Expr:
    return mul(*factors) if factors else _ONE


def _d(e: Expr, x: Symbol, n: int = 1) -> Expr:
    """The ``n``-th derivative of a rational function, normalised."""
    return _normal(e.diff(x, n)) if n else e


def _padded(L: LinearOperator, n: int) -> list[Expr]:
    """The coefficients ``[a_0, ..., a_{n-1}]`` of an operator of order
    below ``n``."""
    return list(L.coefficients) + [_ZERO]*(n - len(L.coefficients))


# ---------------------------------------------------------------------------
# operators

def _operator(coefficients: Sequence[Expr], x: Symbol) -> Optional[LinearOperator]:
    """The monic operator of order three with the coefficients ``[a_0,
    a_1, a_2, a_3]``, ``None`` when they are not rational functions of
    ``x`` or the order is not three."""
    normalised: list[Expr] = []
    for c in coefficients:
        if not isinstance(c, Expr) or not c.is_rational_function(x):
            return None
        normalised.append(_normal(c))
    L = LinearOperator(normalised, x)
    if L.order != 3:
        return None
    return L.monic()


def _twisted(L: LinearOperator, rho: Expr) -> LinearOperator:
    """The operator whose solutions are ``y*exp(Integral(rho))`` for the
    solutions ``y`` of ``L`` (``rho`` rational): Leibniz's rule on ``L(f
    u)/f`` with ``f'/f = -rho``, as in
    :meth:`~sympy_extras.solvers.linear_ode.LinearOperator.transformed`;
    monic when ``L`` is. Over the native field of rational functions
    (:class:`_Functions`), on the expressions when it does not take the
    coefficients."""
    x = L.x
    try:
        F = _Functions(list(L.coefficients) + [rho], x)
        twisted = F.twisted([F.of(c) for c in L.coefficients], F.of(_normal(-rho)))
        return LinearOperator([F.expr(c) for c in twisted], x)
    except _FAILURES:
        pass
    sigma = _normal(-rho)
    ratios: list[Expr] = [_ONE]
    for _ in range(L.order):
        ratios.append(_normal(ratios[-1].diff(x) + sigma*ratios[-1]))
    shifted: list[Expr] = [_ZERO]*(L.order + 1)
    for i, a in enumerate(L.coefficients):
        if a == _ZERO:
            continue
        for l in range(i + 1):
            shifted[l] = shifted[l] + comb(i, l)*a*ratios[i - l]
    return LinearOperator([_normal(c) for c in shifted], x)


def _square_defect(L: LinearOperator) -> Expr:
    """The left side of [vH07]_ (1) for a monic operator of order three:
    zero exactly when it is a symmetric square."""
    x = L.x
    try:
        F = _Functions(L.coefficients, x)
        return F.expr(F.square_defect([F.of(c) for c in L.coefficients]))
    except _FAILURES:
        pass
    a0, a1, a2 = L.coefficients[0], L.coefficients[1], L.coefficients[2]
    return _normal(_d(a2, x, 2) + 6*a0 - 3*_d(a1, x) + 2*a2*(_d(a2, x) - a1 + 2*a2**2/9))


def symmetric_square_root(L: LinearOperator) -> Optional[LinearOperator]:
    """The monic second order operator ``L_2`` whose symmetric square is
    the monic form of the third order ``L``, or ``None`` ([vH07]_ (1),
    (2); [Si85]_ Lemma 3.4).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.linear_ode import LinearOperator
    >>> from sympy_extras.solvers.third_order import symmetric_square_root
    >>> x = Symbol('x')
    >>> airy = LinearOperator([-x, Integer(0), Integer(1)], x)
    >>> airy.symmetric_power(2)
    LinearOperator([-2, -4*x, 0, 1], x)
    >>> symmetric_square_root(airy.symmetric_power(2))
    LinearOperator([-x, 0, 1], x)
    >>> symmetric_square_root(LinearOperator([Integer(1), Integer(0), Integer(0), Integer(1)], x)) is None
    True
    """
    if L.order != 3:
        return None
    M = L.monic()
    x = L.x
    try:
        F = _Functions(M.coefficients, x)
        root = F.square_root([F.of(c) for c in M.coefficients])
    except _FAILURES:
        pass
    else:
        return None if root is None else LinearOperator([F.expr(c) for c in root], x)
    if _square_defect(M) != _ZERO:
        return None
    a1, a2 = M.coefficients[1], M.coefficients[2]
    q = _normal(-(_d(a2, x)/3 - a1 + 2*a2**2/9)/4)
    return LinearOperator([q, _normal(a2/3), _ONE], x)


def gauge_image(L: LinearOperator, R: LinearOperator) -> Optional[tuple[LinearOperator, LinearOperator]]:
    """``(L_R, S)``: the monic operator whose solutions are the images
    ``R(y)`` of the solutions of ``L``, and the inverse map ``S`` (of
    order below that of ``L``, ``S(R(y)) = y``); ``None`` when ``R`` is
    not a bijection of the solutions (a common solution of ``R`` and
    ``L``). The remainders of ``\\partial^i R`` modulo ``L`` (on the right)
    give both: a linear relation among the first ``n + 1`` of them is
    ``L_R``, and ``S`` solves ``\\sum s_i \\partial^i R \\equiv 1``
    ([vH07]_ 1.2).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.linear_ode import LinearOperator
    >>> from sympy_extras.solvers.third_order import gauge_image
    >>> x = Symbol('x')
    >>> airy = LinearOperator([-x, Integer(0), Integer(1)], x)
    >>> gauge_image(airy, LinearOperator([Integer(0), Integer(1)], x))   # the derivatives
    (LinearOperator([-x, -1/x, 1], x), LinearOperator([0, 1/x], x))
    """
    x = L.x
    n = L.order
    if n < 1:
        return None
    M = L.monic()
    if R.order < n:
        try:
            F = _Functions(list(M.coefficients) + list(R.coefficients), x)
            fast = F.gauge([F.of(c) for c in M.coefficients], [F.of(c) for c in R.coefficients])
        except _FAILURES:
            fast = None
        else:
            if fast is None:
                return None
        if fast is not None:
            image, inverse = fast
            return (LinearOperator([F.expr(c) for c in image], x),
                    LinearOperator([F.expr(c) for c in inverse], x))
    D = LinearOperator([_ZERO, _ONE], x)
    vectors: list[list[Expr]] = []
    remainder = R.right_remainder(M)
    for _ in range(n + 1):
        vectors.append(_padded(remainder, n))
        remainder = (D*remainder).right_remainder(M)
    square = [[vectors[i][j] for i in range(n)] for j in range(n)]
    inverse_rows = _inverse(square)
    if inverse_rows is None:
        return None
    S = LinearOperator([_normal(inverse_rows[i][0]) for i in range(n)], x)
    rows = [[vectors[i][j] for i in range(n + 1)] for j in range(n)]
    for relation in _nullspace(rows, n + 1):
        if relation[-1] != _ZERO:
            return LinearOperator([_normal(c/relation[-1]) for c in relation], x), S
    return None


# ---------------------------------------------------------------------------
# conics over Q(x): van Hoeij and Cremona's lattice method

def _rational_square_split(q: Rational) -> tuple[Expr, Expr]:
    """``(core, root)`` with ``q = core*root**2`` and ``core`` a squarefree
    integer."""
    n = int(q.p)*int(q.q)
    if n == 0:
        return _ZERO, _ONE
    sign = 1 if n > 0 else -1
    core, root = 1, 1
    for prime, e in factorint(abs(n)).items():
        if e % 2:
            core *= prime
        root *= prime**(e//2)
    return Integer(sign*core), Rational(root, int(q.q))


def _square_split(alpha: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(core, root)`` with ``alpha = core*root**2``, ``core`` squarefree
    in ``x`` (and a squarefree integer content), ``None`` when the native
    ``sqf_list`` cannot take ``alpha``."""
    try:
        content, factors = sqf_list(alpha, x)
    except _FAILURES:
        return None
    core: Expr = _ONE
    root: Expr = _ONE
    for f, m in factors:
        if not isinstance(m, Integer):
            return None
        k = int(m)
        if k % 2:
            core = core*f
        if k >= 2:
            root = root*f**(k//2)
    if isinstance(content, Rational):
        content_core, content_root = _rational_square_split(content)
    else:
        content_core, content_root = content, _ONE
    return expand(content_core*core), content_root*root


def _degree(e: Expr, x: Symbol) -> int:
    return UPoly.of(e, x).degree()


def _constant_sqrt(v: Expr) -> tuple[Expr, bool]:
    """A square root of a constant and whether it lies in the field of the
    constants (a rational number, or a rational function of the
    parameters with even multiplicities); ``sqrt(v)`` otherwise."""
    v = _normal(v)
    if isinstance(v, Rational):
        r = sqrt(v)
        return r, isinstance(r, Rational)
    num, den = v.as_numer_denom()
    parts: list[Expr] = []
    for part in (num, den):
        try:
            content, factors = factor_list(part)
        except _FAILURES:
            return sqrt(v), False
        if not isinstance(content, Rational):
            return sqrt(v), False
        root = sqrt(content)
        if not isinstance(root, Rational):
            return sqrt(v), False
        value: Expr = root
        for f, m in factors:
            if not isinstance(m, Integer) or int(m) % 2:
                return sqrt(v), False
            value = value*f**(int(m)//2)
        parts.append(value)
    return _normal(parts[0]/parts[1]), True


def _inverse_mod(a: UPoly, P: UPoly) -> Optional[UPoly]:
    """The inverse of ``a`` modulo ``P`` over the field of the coefficients
    (the extended Euclidean algorithm on :class:`UPoly`), ``None`` when
    they have a common factor."""
    x = P.x
    r0, r1 = P, a.rem(P)
    s0, s1 = UPoly({}, x), UPoly({0: _ONE}, x)
    while not r1.is_zero:
        quotient, remainder = r0.div(r1)
        product = UPoly.of(expand(quotient.as_expr()*s1.as_expr()), x)
        r0, r1 = r1, remainder
        s0, s1 = s1, s0 - product
    if r0.degree() != 0:
        return None
    return s0.scaled(_ONE/r0.coeff(0)).rem(P)


def _sqrt_mod(f: Expr, p: Expr, x: Symbol) -> Optional[Expr]:
    """A polynomial ``t`` with ``t**2 = f`` modulo the irreducible ``p``
    (``f`` a rational function whose denominator is prime to ``p``), or
    ``None`` when ``f`` is not a square in ``Q[x]/(p)`` (or the norms
    tried are not squarefree). Trager's norm: the factors ``h`` over ``Q``
    of ``N(U) = Res_x(p, (U + j x)**2 - f)`` are reduced modulo ``(U + j
    x)**2 - f`` over ``Q[x]/(p)``; a remainder ``alpha U + beta`` with
    ``alpha`` nonzero gives the root ``U = -beta/alpha``, so ``t = U + j
    x``."""
    P = UPoly.of(p, x)
    num, den = _normal(f).as_numer_denom()
    inverse = _inverse_mod(UPoly.of(den, x), P)
    if inverse is None:
        return None
    F = UPoly.of(expand(num*inverse.as_expr()), x).rem(P)
    if F.is_zero:
        return _ZERO
    if F.degree() == 0:
        root, rational = _constant_sqrt(F.coeff(0))
        if rational:
            return root
    U = Dummy('U')
    for j in range(4):
        quadratic = expand((U + j*x)**2 - F.as_expr())
        try:
            norm = resultant(p, quadratic, x)
            _, factors = factor_list(norm, U)
        except _FAILURES:
            continue
        if any(m != _ONE for _, m in factors):
            continue
        for h, _ in factors:
            try:
                r = UPoly.of(h, U).rem(UPoly.of(quadratic, U))
                alpha = UPoly.of(expand(r.coeff(1)), x).rem(P)
                beta = UPoly.of(expand(r.coeff(0)), x).rem(P)
                if alpha.is_zero:
                    continue
                alpha_inverse = _inverse_mod(alpha, P)
                if alpha_inverse is None:
                    continue
                s = UPoly.of(expand(-beta.as_expr()*alpha_inverse.as_expr()), x).rem(P)
            except _FAILURES:
                continue
            t = UPoly.of(expand(s.as_expr() + j*x), x).rem(P)
            check = UPoly.of(expand(t.as_expr()**2), x).rem(P) - F
            if check.is_zero:
                return t.as_expr()
        return None
    return None


def _constant_conic(leading: list[Expr]) -> Optional[list[Expr]]:
    """A nonzero ``v`` with ``sum leading[i]*v[i]**2 = 0`` over the
    constants: a rational one by
    :func:`~sympy_extras.solvers.conics.cone_point` when there is one,
    else one with a square root of a constant."""
    from .conics import cone_point
    l0, l1, l2 = leading
    if all(isinstance(l, Rational) for l in leading):
        scale = 1
        for l in leading:
            if isinstance(l, Rational):
                scale = scale*int(l.q)
        integers: list[int] = []
        for l in leading:
            if isinstance(l, Rational):
                integers.append(int(l.p)*(scale//int(l.q)))
        try:
            _, point = cone_point((integers[0], integers[1], integers[2], 0, 0, 0))
        except ValueError:
            point = None
        if point is not None:
            return [Integer(v) for v in point]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        root, rational = _constant_sqrt(-leading[j]/leading[i])
        if rational:
            v = [_ZERO, _ZERO, _ZERO]
            v[i], v[j] = root, _ONE
            return v
    root, _ = _constant_sqrt(-l1/l0)
    return [root, _ONE, _ZERO]


def _reduced_conic(alphas: list[Expr], x: Symbol) -> Optional[tuple[list[Expr], list[Expr]]]:
    """``(alphas, scales)``: the diagonal form made polynomial,
    squarefree and coprime in pairs, ``X_i = scales[i]*X_i'``
    ([vHC06]_ section 2; Legendre's reduction over ``Q``)."""
    scales: list[Expr] = [_ONE, _ONE, _ONE]
    current: list[Expr] = []
    for i, alpha in enumerate(alphas):
        num, den = _normal(alpha).as_numer_denom()
        current.append(expand(num*den))
        scales[i] = scales[i]*den
    for _ in range(64):
        for i in range(3):
            split = _square_split(current[i], x)
            if split is None:
                return None
            current[i] = split[0]
            scales[i] = _normal(scales[i]/split[1])
        common = _polynomial_gcd(_polynomial_gcd(current[0], current[1], x), current[2], x)
        if common.has(x):
            current = [_normal(c/common) for c in current]
            continue
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            g = _polynomial_gcd(current[i], current[j], x)
            if g.has(x):
                current[i] = _normal(current[i]/g)
                current[j] = _normal(current[j]/g)
                current[k] = expand(current[k]*g)
                scales[k] = scales[k]*g
                break
        else:
            return current, scales
    return None


def conic_point(c: Expr, d: Expr, x: Symbol) -> Optional[tuple[Expr, Expr, Expr]]:
    """A nonzero solution ``(X, Y, Z)`` of ``X**2 + c*Y**2 + d*Z**2 = 0``
    for rational functions ``c, d`` of ``x``: rational functions over the
    field of the coefficients when the lattice method of van Hoeij and
    Cremona [vHC06]_ finds such a point, with the constants extended by
    square roots where a local condition (modulo a linear factor, or at
    infinity) requires it; ``None`` when a square root modulo an
    irreducible factor of degree two or more does not exist in its
    residue field, or the coefficients are not taken by the polynomial
    routines.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.third_order import conic_point
    >>> x = Symbol('x')
    >>> conic_point(Integer(-12), 48*(x - 1)**2/x**2, x)
    (0, 1/2, x/(4*x - 4))
    >>> X, Y, Z = conic_point(-x, x - 1, x)
    >>> (X**2 - x*Y**2 + (x - 1)*Z**2).expand()
    0
    >>> conic_point(x, -x**2 - 1, x) is None   # -x is not a square modulo x**2 + 1
    True
    """
    c, d = _normal(c), _normal(d)
    if c == _ZERO:
        return _ZERO, _ONE, _ZERO
    if d == _ZERO:
        return _ZERO, _ZERO, _ONE
    try:
        reduced = _reduced_conic([_ONE, c, d], x)
    except _FAILURES:
        return None
    if reduced is None:
        return None
    alphas, scales = reduced
    try:
        point = _lattice_point(alphas, x)
    except _FAILURES:
        return None
    if point is None:
        return None
    X, Y, Z = (_normal(scales[i]*point[i]) for i in range(3))
    if _normal(expand(X**2 + c*Y**2 + d*Z**2)) != _ZERO:
        return None
    return X, Y, Z


def _root_condition(beta: Expr, target: Expr, j: int, k: int, bounds: list[int],
                    position: dict[tuple[int, int], int], x: Symbol) -> list[Expr]:
    """The row of the condition ``X_j(beta) = t X_k(beta)`` at a root
    ``beta`` of ``alpha_i``, ``t**2 = target(beta)``."""
    t, _ = _constant_sqrt(_replaced(target, {x: beta}))
    row: list[Expr] = [_ZERO]*len(position)
    for m in range(bounds[j] + 1):
        row[position[(j, m)]] = row[position[(j, m)]] + beta**m
    for m in range(bounds[k] + 1):
        row[position[(k, m)]] = row[position[(k, m)]] - t*beta**m
    return row


def _lattice_point(alphas: list[Expr], x: Symbol) -> Optional[list[Expr]]:
    """A nonzero zero of ``sum alphas[i]*X_i**2`` for polynomials which
    are squarefree and coprime in pairs ([vHC06]_)."""
    degrees = [_degree(a, x) for a in alphas]
    n = sum(degrees)
    same = degrees[0] % 2 == degrees[1] % 2 == degrees[2] % 2
    # deg alpha_i X_i**2 < n (or <= n when the parities agree)
    bounds = [(n - e)//2 if same else (n - e + 1)//2 - 1 for e in degrees]
    columns: list[tuple[int, int]] = [(i, m) for i in range(3) for m in range(bounds[i] + 1)]
    position = {key: p for p, key in enumerate(columns)}
    rows: list[list[Expr]] = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for p, _ in _factor_list(alphas[i], x):
            P = UPoly.of(p, x)
            if P.degree() < 1:
                continue
            target = _normal(-alphas[k]/alphas[j])
            if P.degree() == 1:
                rows.append(_root_condition(_normal(-P.coeff(0)/P.coeff(1)), target, j, k, bounds, position, x))
                continue
            t_poly = _sqrt_mod(target, p, x)
            if t_poly is None:
                # no square root in Q[x]/(p): a point needs the constants
                # extended by the roots of p and more, refused
                return None
            block: list[list[Expr]] = [[_ZERO]*len(columns) for _ in range(P.degree())]
            for m in range(bounds[j] + 1):
                reduced = UPoly.of(x**m, x).rem(P)
                for r in range(P.degree()):
                    block[r][position[(j, m)]] = block[r][position[(j, m)]] + reduced.coeff(r)
            for m in range(bounds[k] + 1):
                reduced = UPoly.of(expand(t_poly*x**m), x).rem(P)
                for r in range(P.degree()):
                    block[r][position[(k, m)]] = block[r][position[(k, m)]] - reduced.coeff(r)
            rows.extend(block)
    space = _nullspace(rows, len(columns)) if rows else \
        [[_ONE if q == p else _ZERO for q in range(len(columns))] for p in range(len(columns))]
    if not space:
        return None
    if not same:
        vector = space[0]
    else:
        tops = [position[(i, bounds[i])] for i in range(3)]
        # a combination whose leading coefficients vanish is a strict solution
        relations = _nullspace([[w[t] for w in space] for t in tops], len(space))
        if relations:
            weights = relations[0]
        else:
            if len(space) != 3:
                return None
            leading = [UPoly.of(a, x).LC() for a in alphas]
            v = _constant_conic(leading)
            if v is None:
                return None
            inverse = _inverse([[w[t] for w in space] for t in tops])
            if inverse is None:
                return None
            weights = [_normal(_sum([inverse[l][i]*v[i] for i in range(3)])) for l in range(3)]
        vector = [_normal(_sum([weights[l]*space[l][q] for l in range(len(space))])) for q in range(len(columns))]
    point: list[Expr] = []
    for i in range(3):
        point.append(_normal(_sum([vector[position[(i, m)]]*x**m for m in range(bounds[i] + 1)])))
    if all(e == _ZERO for e in point):
        return None
    return point


# ---------------------------------------------------------------------------
# the reduction

class SecondOrderReduction:
    """A third order operator ``L_3`` written through a second order one:
    the solutions of ``L_3`` are ``factor*S(w_a*w_b)`` for the solutions
    ``w_a, w_b`` of ``second_order``, with the operator ``S`` of order two
    at most (``1`` when ``L_3`` is a symmetric square up to the factor).

    ``factor`` is ``exp(Integral(rho))`` written as powers and an
    exponential, ``rho`` its rational logarithmic derivative."""

    def __init__(self, second_order: LinearOperator, inverse_gauge: LinearOperator, rho: Expr) -> None:
        self.second_order: Final[LinearOperator] = second_order
        self.inverse_gauge: Final[LinearOperator] = inverse_gauge
        self.rho: Final[Expr] = rho

    def __repr__(self) -> str:
        return "SecondOrderReduction(%s, %s, %s)" % (self.second_order, self.inverse_gauge, self.rho)

    def solutions(self, w: Sequence[Expr]) -> Optional[list[Expr]]:
        """The basis ``factor*S(w_a*w_b)`` of ``L_3`` from a basis ``w`` of
        the second order operator (``None`` when the factor is not
        found)."""
        x = self.second_order.x
        factor = _exp_integral(self.rho, x) if self.rho != _ZERO else _ONE
        if factor is None:
            return None
        q, p = self.second_order.coefficients[0], self.second_order.coefficients[1]
        s = _padded(self.inverse_gauge, 3)
        # S(F) = s0 F + s1 F' + s2 F'', F = wa wb, w'' = -p w' - q w
        alpha = _normal(s[0] - 2*q*s[2])
        beta = _normal(s[1] - p*s[2])
        gamma = _normal(2*s[2])
        found: list[Expr] = []
        for a, b in ((0, 0), (0, 1), (1, 1)):
            wa, wb = w[a], w[b]
            terms: list[Expr] = []
            if alpha != _ZERO:
                terms.append(alpha*wa*wb)
            if beta != _ZERO:
                terms.append(beta*(wa.diff(x)*wb + wa*wb.diff(x)))
            if gamma != _ZERO:
                terms.append(gamma*wa.diff(x)*wb.diff(x))
            found.append(factor*_sum(terms))
        return found


def _residue_rounding(rho: Expr, x: Symbol) -> Expr:
    """``s = prod g**[c]`` over the simple irreducible factors ``g`` of the
    denominator of ``rho`` at which the residue ``c`` of ``rho`` is a
    rational number, ``[c]`` the nearest integer: ``rho - s'/s`` has the
    residues ``c - [c]`` ([vH07]_ 2.3)."""
    num, den = _normal(rho).as_numer_denom()
    try:
        num_poly = UPoly.of(num, x)
        den_poly = UPoly.of(den, x)
    except ValueError:
        return _ONE
    if den_poly.degree() < 1:
        return _ONE
    factors: list[Expr] = []
    for g_expr, multiplicity in _factor_list(den, x):
        if multiplicity != 1:
            continue
        g = UPoly.of(g_expr, x)
        if g.degree() < 1:
            continue
        cofactor, remainder = den_poly.div(g)
        if not remainder.is_zero:
            continue
        target = num_poly.rem(g)
        unit = UPoly.of(_normal(expand(cofactor.as_expr()*g.diff().as_expr())), x).rem(g)
        if target.is_zero or unit.is_zero or target.degree() != unit.degree():
            continue
        c = _normal(target.LC()/unit.LC())
        if not isinstance(c, Rational) or not (target - unit.scaled(c)).is_zero:
            continue
        nearest = int((2*c.p + c.q)//(2*c.q))
        if nearest:
            factors.append(g_expr**nearest)
    return _product(factors)


class _Functions:
    """The native field ``Q(x, parameters)`` of sparse rational functions
    (``x`` its first variable): the operator arithmetic of the order six
    symmetric square, done on expressions, spends its time in
    ``cancel``."""

    def __init__(self, exprs: Sequence[Expr], x: Symbol) -> None:
        parameters = sorted({s for e in exprs for s in e.free_symbols if isinstance(s, Symbol) and s != x},
                            key=lambda s: s.sort_key())
        names = ['_t3x'] + ['_t3p%d' % i for i in range(len(parameters))]
        self.x: Final[Symbol] = x
        self.renamed: Final[dict[Basic, Basic]] = {s: Symbol(n) for s, n in zip([x] + parameters, names)}
        self.restored: Final[dict[Basic, Basic]] = {Symbol(n): s for s, n in zip([x] + parameters, names)}
        self.field: Final[SparseFractionField[Fraction]] = SparseFractionField(RationalPolynomialRing(names))

    def of(self, e: Expr) -> SparseFracElement[Fraction]:
        return self.field.from_expr(_replaced(e, self.renamed))

    def expr(self, v: SparseFracElement[Fraction]) -> Expr:
        return _replaced(self.field.to_expr(v), self.restored)

    def diff(self, v: SparseFracElement[Fraction]) -> SparseFracElement[Fraction]:
        return self.field.diff(v, 0)

    def twisted(self, coefficients: list[SparseFracElement[Fraction]], sigma: SparseFracElement[Fraction]
                ) -> list[SparseFracElement[Fraction]]:
        """:func:`_twisted` with ``sigma = -rho`` (``L(f u)/f`` for
        ``f'/f = sigma``)."""
        K = self.field
        n = len(coefficients) - 1
        ratios = [K.one]
        for _ in range(n):
            ratios.append(K.add(self.diff(ratios[-1]), K.mul(sigma, ratios[-1])))
        shifted = [K.zero]*(n + 1)
        for i, a in enumerate(coefficients):
            if K.is_zero(a):
                continue
            for l in range(i + 1):
                shifted[l] = K.add(shifted[l], K.mul(K.mul(K.from_int(comb(i, l)), a), ratios[i - l]))
        return shifted

    def symmetric_square(self, coefficients: list[SparseFracElement[Fraction]]
                         ) -> Optional[list[SparseFracElement[Fraction]]]:
        """The monic symmetric square of a monic operator of order three
        when it has order six (``None`` otherwise): the system of the
        monomials ``y**2, y*y', y'**2, y*y'', y'*y'', y''**2`` and the
        cyclic vector ``y**2`` (:func:`~sympy_extras.solvers.linear_ode._symmetric_system`)."""
        K = self.field
        monomials = [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)]
        position = {e: p for p, e in enumerate(monomials)}
        size = len(monomials)
        system = [[K.zero]*size for _ in range(size)]
        for p, e in enumerate(monomials):
            for i in range(3):
                if e[i] == 0:
                    continue
                lowered = list(e)
                lowered[i] -= 1
                if i < 2:
                    raised = list(lowered)
                    raised[i + 1] += 1
                    q = position[(raised[0], raised[1], raised[2])]
                    system[p][q] = K.add(system[p][q], K.from_int(e[i]))
                else:
                    for j in range(3):
                        if K.is_zero(coefficients[j]):
                            continue
                        raised = list(lowered)
                        raised[j] += 1
                        q = position[(raised[0], raised[1], raised[2])]
                        system[p][q] = K.sub(system[p][q], K.mul(K.from_int(e[i]), coefficients[j]))
        rows = [[K.one] + [K.zero]*(size - 1)]
        for _ in range(size):
            v = rows[-1]
            following = []
            for j in range(size):
                value = self.diff(v[j])
                for i in range(size):
                    if not K.is_zero(v[i]) and not K.is_zero(system[i][j]):
                        value = K.add(value, K.mul(v[i], system[i][j]))
                following.append(value)
            rows.append(following)
        relations = K.nullspace([[rows[j][i] for j in range(size + 1)] for i in range(size)], size + 1)
        if len(relations) != 1 or K.is_zero(relations[0][-1]):
            return None
        last = K.invert(relations[0][-1])
        return [K.mul(c, last) for c in relations[0]]

    def rational(self, p: int, q: int = 1) -> SparseFracElement[Fraction]:
        K = self.field
        return K.mul(K.from_int(p), K.invert(K.from_int(q)))

    def square_defect(self, a: list[SparseFracElement[Fraction]]) -> SparseFracElement[Fraction]:
        """[vH07]_ (1): ``a2'' + 6 a0 - 3 a1' + 2 a2 (a2' - a1 + 2 a2**2/9)``."""
        K = self.field
        a0, a1, a2 = a[0], a[1], a[2]
        d2 = self.diff(a2)
        inner = K.add(K.sub(d2, a1), K.mul(self.rational(2, 9), K.mul(a2, a2)))
        total = K.add(self.diff(d2), K.mul(K.from_int(6), a0))
        total = K.sub(total, K.mul(K.from_int(3), self.diff(a1)))
        return K.add(total, K.mul(K.mul(K.from_int(2), a2), inner))

    def square_root(self, a: list[SparseFracElement[Fraction]]) -> Optional[list[SparseFracElement[Fraction]]]:
        """[vH07]_ (2): ``[q, p, 1]`` of ``L_2``, or ``None``."""
        K = self.field
        if not K.is_zero(self.square_defect(a)):
            return None
        a1, a2 = a[1], a[2]
        inner = K.add(K.sub(K.mul(self.rational(1, 3), self.diff(a2)), a1),
                      K.mul(self.rational(2, 9), K.mul(a2, a2)))
        return [K.mul(self.rational(-1, 4), inner), K.mul(self.rational(1, 3), a2), K.one]

    def conic(self, a: list[SparseFracElement[Fraction]]) -> Optional[tuple[SparseFracElement[Fraction], ...]]:
        """``(c, c', d)`` of [vH07]_ (3), (4) and of the diagonal form
        ``X**2 + c Y**2 + d Z**2`` for the monic ``a`` (with ``1`` a
        solution of its symmetric square, checked by ``c' = 2 (a0 - a2
        c)/3``); ``None`` when it is a symmetric square or not
        normalised."""
        K = self.field
        a0, a1, a2 = a[0], a[1], a[2]
        defect = self.square_defect(a)
        if K.is_zero(defect):
            return None
        d0 = self.diff(a0)
        inner = K.add(K.sub(K.mul(self.rational(4, 9), K.mul(a2, a2)), K.mul(self.rational(1, 3), self.diff(a2))),
                      K.mul(K.from_int(4), a1))
        numerator = K.add(K.add(self.diff(d0), K.mul(self.rational(7, 3), K.mul(d0, a2))), K.mul(a0, inner))
        c = K.mul(numerator, K.invert(defect))
        c1 = self.diff(c)
        if not K.is_zero(K.sub(c1, K.mul(self.rational(2, 3), K.sub(a0, K.mul(a2, c))))):
            return None
        if K.is_zero(c):
            return c, c1, K.zero
        E = K.add(K.add(K.mul(self.rational(1, 2), self.diff(c1)), K.mul(a1, c)),
                  K.mul(self.rational(1, 2), K.mul(a2, c1)))
        d = K.sub(K.sub(E, K.mul(c, c)), K.mul(K.mul(c1, c1), K.invert(K.mul(K.from_int(4), c))))
        return c, c1, d

    def gauge(self, a: list[SparseFracElement[Fraction]], b: list[SparseFracElement[Fraction]]
              ) -> Optional[tuple[list[SparseFracElement[Fraction]], list[SparseFracElement[Fraction]]]]:
        """:func:`gauge_image` for the monic ``a`` of order ``n`` and ``R``
        of order below ``n``: the remainders of ``D**i R``, ``D (sum v_i
        D**i) = sum (v_i' + v_{i-1}) D**i`` with ``D**n = -sum a_i D**i``;
        ``None`` when ``R`` is not a bijection of the solutions."""
        K = self.field
        n = len(a) - 1
        vectors = [list(b) + [K.zero]*(n - len(b))]
        for _ in range(n):
            last = vectors[-1]
            top = last[n - 1]
            following = [self.diff(last[0])] + [K.add(last[i - 1], self.diff(last[i])) for i in range(1, n)]
            vectors.append([K.sub(following[i], K.mul(top, a[i])) for i in range(n)])
        augmented = [[vectors[i][j] for i in range(n)] + [K.from_int(-1) if j == 0 else K.zero] for j in range(n)]
        solutions = K.nullspace(augmented, n + 1)
        if len(solutions) != 1 or K.is_zero(solutions[0][n]):
            return None
        scale = K.invert(solutions[0][n])
        inverse = [K.mul(c, scale) for c in solutions[0][:n]]
        relations = K.nullspace([[vectors[i][j] for i in range(n + 1)] for j in range(n)], n + 1)
        if len(relations) != 1 or K.is_zero(relations[0][n]):
            return None
        unit = K.invert(relations[0][n])
        return [K.mul(c, unit) for c in relations[0]], inverse

    def cleared(self, coefficients: list[SparseFracElement[Fraction]]) -> list[SparseFracElement[Fraction]]:
        """The coefficients times the least common multiple of their
        denominators."""
        K = self.field
        ring = K.ring
        common = ring.one
        for c in coefficients:
            common = ring.lcm(common, c.denom)
        return [K.mul(c, K.from_ring(common)) for c in coefficients]

    def operator(self, coefficients: list[SparseFracElement[Fraction]]) -> LinearOperator:
        """The operator with polynomial coefficients (the denominators
        cleared in the field)."""
        K = self.field
        ring = K.ring
        common = ring.one
        for c in coefficients:
            common = ring.lcm(common, c.denom)
        return LinearOperator([self.expr(K.mul(c, K.from_ring(common))) for c in coefficients], self.x)


def _cube_root_exponents(exponents: list[Expr]) -> list[Expr]:
    """One exponent of each class modulo the integers in ``Z/3``, the
    smallest (the polynomial of the ansatz takes the integer shifts)."""
    chosen: list[Expr] = []
    for e in sorted((e for e in exponents if isinstance(e, Rational) and 3 % int(e.q) == 0),
                    key=lambda r: Fraction(int(r.p), int(r.q))):
        if not any(isinstance(_normal(e - r), Integer) for r in chosen):
            chosen.append(e)
    return chosen


def _bounded_polynomial_solutions(F: _Functions, M: list[SparseFracElement[Fraction]], bound: int) -> list[Expr]:
    """The polynomial solutions of degree at most ``bound`` of the operator
    with the coefficients ``M``: the images ``M(x**k)`` in the field and
    the linear system of their coefficients."""
    K = F.field
    x = F.x
    cleared = F.cleared(M)
    generator = K.gens[0]
    images: list[Expr] = []
    for k in range(bound + 1):
        total = K.zero
        for i, m in enumerate(cleared):
            if i > k or K.is_zero(m):
                continue
            weight = 1
            for j in range(i):
                weight *= k - j
            total = K.add(total, K.mul(K.mul(m, K.from_int(weight)), K.pow(generator, k - i)))
        images.append(F.expr(total))
    columns = [UPoly.of(expand(image), x) for image in images]
    top = max((c.degree() for c in columns), default=-1)
    if top < 0:
        return [x**k for k in range(bound + 1)]
    rows = [[c.coeff(j) for c in columns] for j in range(top + 1)]
    return [_sum([v*x**k for k, v in enumerate(vector)]) for vector in _nullspace(rows, bound + 1)]


def _invariant_values(L: LinearOperator) -> list[Expr]:
    """The exponential solutions ``u`` of the symmetric square of the
    monic ``L`` without term in ``\\partial^2``, ``u**3`` rational
    ([vH07]_ 2.1): ``u = prod (x - c)**e_c P(x)``, with ``e_c`` in ``Z/3``
    at the singular points ``c`` of ``L`` (``u`` is analytic where ``L`` is
    regular), the sums of two exponents of ``L`` at a regular singular
    point (those of its symmetric square), and the degree of the
    polynomial ``P`` from the exponents at infinity (sums of two again
    when ``L`` is regular singular there; those of the symmetric square
    otherwise). The ansatz of
    :func:`~sympy_extras.solvers.linear_ode.hyperexponential_solutions`
    without exponential parts, with the local data of the order three
    operator, on the native field of rational functions."""
    from .linear_ode import _exponents_status, _indicial_at, _indicial_at_infinity, _places
    x = L.x
    try:
        F = _Functions(L.coefficients, x)
        square = F.symmetric_square([F.of(c) for c in L.coefficients])
    except _FAILURES:
        return []
    if square is None:
        return []
    P3 = _polynomial_operator(L)
    L6: Optional[LinearOperator] = None
    places: list[tuple[Expr, list[Expr]]] = []
    for q, _ in _places(P3.coefficients[-1], x):
        indicial = _indicial_at(P3, q)
        roots = _all_roots(indicial.as_expr(), indicial.x) if indicial.degree() == 3 else None
        if roots is not None:
            sums = [_normal(roots[i] + roots[j]) for i in range(3) for j in range(i, 3)]
        else:
            if L6 is None:
                L6 = _polynomial_operator(F.operator(square))
            sums, _complete = _exponents_status(L6, q)
        chosen = _cube_root_exponents(sums)
        if not chosen:
            return []
        places.append((q.as_expr(), chosen))
    at_infinity = _indicial_at_infinity(P3)
    degrees: Optional[list[Expr]] = None
    if at_infinity.degree() == 3:
        found = _all_roots(at_infinity.as_expr(), at_infinity.x)
        if found is not None:
            degrees = [_normal(found[i] + found[j]) for i in range(3) for j in range(i, 3)]
    if degrees is None:
        if L6 is None:
            L6 = _polynomial_operator(F.operator(square))
        at_infinity_6 = _indicial_at_infinity(L6)
        degrees = _all_roots(at_infinity_6.as_expr(), at_infinity_6.x)
        if degrees is None:
            return []
    solutions: list[Expr] = []
    for combination in list(cartesian(*[e for _, e in places]))[:200]:
        degree = _sum([e*UPoly.of(f, x).degree() for (f, _), e in zip(places, combination)])
        bounds = [_normal(target - degree) for target in degrees]
        bound = max((int(b) for b in bounds if isinstance(b, Integer) and int(b) >= 0), default=-1)
        if bound < 0:
            continue
        factor = _product([f**e for (f, _), e in zip(places, combination)])
        sigma = _normal(_sum([e*_d(f, x)/f for (f, _), e in zip(places, combination)]))
        try:
            M = F.twisted(square, F.of(sigma))
            found_polynomials = _bounded_polynomial_solutions(F, M, bound)
        except _FAILURES:
            continue
        for P in found_polynomials:
            solutions.append(factor*P)
    return _independent(solutions, x)


def _exponents_allow_square(L: LinearOperator) -> bool:
    """Whether the local exponents at the rational regular singular points
    allow a gauge equivalent symmetric square: those of the twisted
    symmetric square of an ``L_2`` with exponents ``alpha, beta`` are
    ``2 alpha + g, alpha + beta + g, 2 beta + g``, and a gauge
    transformation moves each of them by an integer, so some ordering
    ``e_1, e_2, e_3`` has ``e_1 + e_3 - 2 e_2`` an integer. ``False`` only
    when the three exponents are known and no ordering does."""
    from .linear_ode import _indicial_at, _places
    P = _polynomial_operator(L)
    for q, _ in _places(P.coefficients[-1], P.x):
        if q.degree() != 1:
            continue
        indicial = _indicial_at(P, q)
        if indicial.degree() != 3:
            continue
        exponents = _all_roots(indicial.as_expr(), indicial.x)
        if exponents is None:
            continue
        verdicts = [_normal(exponents[a] + exponents[b] - 2*exponents[m]).is_integer
                    for m, a, b in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
        if all(v is False for v in verdicts):
            return False
    return True


def _rescaled(image: LinearOperator, inverse: LinearOperator) -> tuple[LinearOperator, LinearOperator]:
    """``R`` multiplied by a rational function ``s`` chosen to make the term
    in ``\\partial^2`` of ``L_R`` small: ``L_R`` twisted by ``s``, ``S``
    composed with ``1/s``."""
    x = image.x
    s = _residue_rounding(_normal(image.coefficients[2]/3), x)
    if s == _ONE:
        return image, inverse
    return _twisted(image, log_derivative(s, x)), inverse*LinearOperator([_normal(1/s)], x)


def _size(L2: LinearOperator) -> int:
    """A measure of a second order operator: the degrees of the numerators
    and denominators of its coefficients."""
    x = L2.x
    total = 0
    for c in L2.coefficients:
        num, den = _normal(c).as_numer_denom()
        for part in (num, den):
            try:
                total += max(UPoly.of(part, x).degree(), 0)
            except ValueError:
                total += 100
    return total


def _conic_candidates(c: Expr, d: Expr, x: Symbol) -> list[list[Expr]]:
    """The points ``(b_0, b_1, b_2)`` of the conic (3) from a point of the
    diagonal form ``X**2 + c Y**2 + d Z**2`` and its sign changes ``(+-X,
    +-Y, Z)`` (different gauge transformations, among which the one with
    the smallest ``L_2`` is taken, [vH07]_ 2.4)."""
    c1 = _d(c, x)
    if c == _ZERO:
        return [[_ZERO, _ONE, _ZERO]]
    point = conic_point(c, d, x)
    if point is None:
        return []
    X, Y, Z = point
    found: list[list[Expr]] = []
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        b = [_normal(sx*X + c*Z), _normal(sy*Y - c1*Z/(2*c)), Z]
        if all(e == _ZERO for e in b):
            continue
        found.append(b)
    return found


def _gauge_reduction(L3: LinearOperator) -> Optional[SecondOrderReduction]:
    """[vH07]_ ReduceOrder 3 -> 2 for a monic ``L3`` which is not a
    symmetric square: the exponential solutions ``u`` of the symmetric
    square of the normalised operator, the conic of each, its points and
    the gauge transformations they give; of those which make ``L_R`` a
    symmetric square (checked), the one with the smallest ``L_2``. The
    coefficients must be rational functions over ``Q`` and the
    parameters (the native field of :class:`_Functions`)."""
    x = L3.x
    if not _exponents_allow_square(L3):
        return None
    try:
        F = _Functions(L3.coefficients, x)
        a = [F.of(c) for c in L3.coefficients]
    except _FAILURES:
        return None
    K = F.field
    a2 = L3.coefficients[2]
    normalised = F.twisted(a, K.mul(F.rational(-1, 3), a[2]))
    for u in _invariant_values(LinearOperator([F.expr(c) for c in normalised], x)):
        r = log_derivative(u, x)
        if not r.is_rational_function(x):
            continue
        try:
            L = F.twisted(normalised, K.mul(F.rational(1, 2), F.of(r)))
            conic = F.conic(L)
        except _FAILURES:
            continue
        if conic is None:
            continue
        c, c1, d = (F.expr(e) for e in conic)
        candidates = [[_ZERO, _ONE, _ZERO]] if c == _ZERO else _conic_candidates(c, d, x)
        operator = LinearOperator([F.expr(e) for e in L], x)
        best: Optional[SecondOrderReduction] = None
        seen: list[LinearOperator] = []
        for b in candidates:
            R = LinearOperator(b, x).primitive()
            if R in seen:
                continue
            seen.append(R)
            gauged = gauge_image(operator, R)
            if gauged is None:
                continue
            image, inverse = _rescaled(*gauged)
            second = symmetric_square_root(image)
            if second is None:
                continue
            if best is None or _size(second) < _size(best.second_order):
                best = SecondOrderReduction(second, inverse, _normal(r/2 - a2/3))
        if best is not None:
            return best
    return None


def reduce_to_second_order(coefficients: Sequence[Expr], x: Symbol) -> Optional[SecondOrderReduction]:
    """The third order equation ``a_3 y''' + a_2 y'' + a_1 y' + a_0 y = 0``
    (``coefficients = [a_0, a_1, a_2, a_3]``, rational functions of ``x``)
    written through a second order one: a symmetric square ([vH07]_ case
    (1)), or gauge equivalent to one (case (3), van Hoeij's ReduceOrder);
    ``None`` when neither is found.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.third_order import reduce_to_second_order
    >>> x = Symbol('x')
    >>> reduce_to_second_order([Integer(-2), -4*x, Integer(0), Integer(1)], x)
    SecondOrderReduction(LinearOperator([-x, 0, 1], x), LinearOperator([1], x), 0)

    van Hoeij's example (ISSAC 2007, 2.3), with solutions in products of
    modified Bessel functions:

    >>> reduction = reduce_to_second_order([12/(x*(x - 1)), -4*(4*x**2 - 2*x + 1)/x**2, -1/(x*(x - 1)),
    ...                                     Integer(1)], x)
    >>> reduction.second_order
    LinearOperator([(2 - 4*x)/x, 0, 1], x)
    """
    L3 = _operator(coefficients, x)
    if L3 is None:
        return None
    root = symmetric_square_root(L3)
    if root is not None:
        return SecondOrderReduction(root, LinearOperator([_ONE], x), _ZERO)
    return _gauge_reduction(L3)


def _second_order_basis(L2: LinearOperator) -> Optional[list[Expr]]:
    """A basis of the solutions of a second order operator, by
    :func:`~sympy_extras.solvers.linear_ode.dsolve_linear`."""
    x = L2.x
    y = Function('y')(x)
    equation = _sum([c*y.diff(x, i) if i else c*y for i, c in enumerate(L2.coefficients)])
    found = dsolve_linear(equation, y, use_dsolve=True, special_values=False)
    found = _independent(found, x)
    if len(found) != 2:
        return None
    return found


# ---------------------------------------------------------------------------
# generalized hypergeometric equations

def _falling(theta: Expr, i: int) -> Expr:
    return _product([theta - j for j in range(i)])


def _theta_terms(L: LinearOperator, c: Optional[Expr], theta: Symbol) -> Optional[dict[int, Expr]]:
    """``L = sum_j t**j Q_j(theta_t)`` (up to a factor) for the local
    variable ``t = x - c``, or ``t = 1/x`` when ``c`` is ``None``
    (``theta_x = -theta_t``): ``t**i D**i`` is the falling factorial of
    ``theta``."""
    x = L.x
    P = L.primitive()
    t = Dummy('t')
    terms: dict[int, Expr] = {}
    for i, a in enumerate(P.coefficients):
        if a == _ZERO:
            continue
        if c is not None:
            # a_i(t + c) t**(-i) [theta]_i
            shifted = UPoly.of(expand(_replaced(a, {x: t + c})), t)
            for k, coefficient in shifted.terms_.items():
                terms[k - i] = terms.get(k - i, _ZERO) + coefficient*_falling(theta, i)
        else:
            # a_i(x) x**(-i) [theta_x]_i, x**k = t**(-k), theta_x = -theta_t
            for k, coefficient in UPoly.of(a, x).terms_.items():
                terms[i - k] = terms.get(i - k, _ZERO) + coefficient*_falling(-theta, i)
    result = {j: expand(q) for j, q in terms.items()}
    return {j: q for j, q in result.items() if q != _ZERO}


def _all_roots(q: Expr, theta: Symbol) -> Optional[list[Expr]]:
    """The roots of a polynomial with their multiplicities, ``None`` when
    some are not found."""
    Q = UPoly.of(q, theta)
    found = _root_multiplicities(Q)
    if sum(found.values()) != Q.degree():
        return None
    roots: list[Expr] = []
    for r, m in found.items():
        roots.extend([r]*m)
    return roots


def _congruent(a: Expr, b: Expr, k: int) -> bool:
    """Whether ``(a - b)/k`` is known to be an integer."""
    return _normal((a - b)/k).is_integer is True


def _hypergeometric_at(L: LinearOperator, c: Optional[Expr]) -> Optional[list[Expr]]:
    """The basis ``t**rho pF2(a; b; lam t**k)`` of an operator with two
    terms in ``theta`` at the point ``c`` (``None``: infinity)."""
    x = L.x
    theta = Dummy('theta')
    terms = _theta_terms(L, c, theta)
    if terms is None or len(terms) != 2:
        return None
    low, high = sorted(terms)
    k = high - low
    Q0 = UPoly.of(terms[low], theta)
    Q1 = UPoly.of(terms[high], theta)
    if Q0.degree() != 3 or Q1.degree() > 3:
        return None
    rhos = _all_roots(terms[low], theta)
    sigmas = _all_roots(terms[high], theta) if Q1.degree() > 0 else []
    if rhos is None or sigmas is None:
        return None
    if any(_congruent(rhos[i], rhos[j], k) for i in range(3) for j in range(i + 1, 3)):
        return None
    lam = _normal(-Q1.LC()*Integer(k)**(Q1.degree() - 3)/Q0.LC())
    local = x - c if c is not None else 1/x
    found: list[Expr] = []
    for i, rho in enumerate(rhos):
        a = [_normal((rho - sigma)/k) for sigma in sigmas]
        b = [_normal(1 + (rho - rhos[j])/k) for j in range(3) if j != i]
        found.append(local**rho*hyper(a, b, lam*local**k))
    return found


def hypergeometric_third_order(coefficients: Sequence[Expr], x: Symbol) -> Optional[list[Expr]]:
    """A basis of solutions ``(x - c)**rho pF2(a; b; lam*(x - c)**k)`` (or
    in ``1/x``) of a third order equation which is a generalized
    hypergeometric equation ([DLMF]_ 16.8.3) for ``p <= 3`` in a local
    variable at a singular point or at infinity, or ``None``
    (``coefficients = [a_0, a_1, a_2, a_3]``).

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.solvers.third_order import hypergeometric_third_order
    >>> x = Symbol('x')

    ``y''' = y``, whose solutions ``exp(w*x)``, ``w**3 = 1``, combine into
    ``0F2(; 1/3, 2/3; x**3/27)`` and its companions:

    >>> hypergeometric_third_order([Integer(-1), Integer(0), Integer(0), Integer(1)], x)
    [x**2*hyper((), (4/3, 5/3), x**3/27), x*hyper((), (2/3, 4/3), x**3/27), hyper((), (1/3, 2/3), x**3/27)]
    """
    L = _operator(coefficients, x)
    if L is None:
        return None
    points: list[Optional[Expr]] = []
    leading = L.primitive().coefficients[3]
    try:
        roots = _root_multiplicities(UPoly.of(leading, x))
    except ValueError:
        roots = {}
    ordered: list[Expr] = sorted(roots, key=lambda r: r.sort_key())
    points.extend(ordered)
    if _ZERO not in points:
        points.append(_ZERO)
    points.append(None)
    for c in points:
        found = _hypergeometric_at(L, c)
        if found is not None:
            return found
    return None


# ---------------------------------------------------------------------------

def third_order_solutions(coefficients: Sequence[Expr], x: Symbol) -> Optional[list[Expr]]:
    """A basis of the solutions of ``a_3 y''' + a_2 y'' + a_1 y' + a_0 y =
    0`` (``coefficients = [a_0, a_1, a_2, a_3]``, rational functions of
    ``x``) through a second order equation or a generalized
    hypergeometric function, or ``None``:

    1. a symmetric square: products of the solutions of the second order
       equation ([vH07]_ case (1));
    2. a generalized hypergeometric equation ``0F2``, ``1F2``, ``2F2``,
       ``3F2`` (:func:`hypergeometric_third_order`);
    3. an equation gauge equivalent to a symmetric square (van Hoeij's
       ReduceOrder, [vH07]_ case (3)).

    The second order equations are solved by
    :func:`~sympy_extras.solvers.linear_ode.dsolve_linear`; the solutions
    are generic in the parameters.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Symbol
    >>> from sympy_extras.solvers.third_order import third_order_solutions
    >>> x = Symbol('x')
    >>> third_order_solutions([Integer(-2), -4*x, Integer(0), Integer(1)], x)   # Airy squared
    [x*besseli(1/3, 2*x**(3/2)/3)**2, x*besseli(1/3, 2*x**(3/2)/3)*besselk(1/3, 2*x**(3/2)/3), x*besselk(1/3, 2*x**(3/2)/3)**2]
    """
    L3 = _operator(coefficients, x)
    if L3 is None:
        return None
    root = symmetric_square_root(L3)
    if root is not None:
        basis = _second_order_basis(root)
        if basis is not None:
            reduction = SecondOrderReduction(root, LinearOperator([_ONE], x), _ZERO)
            found = reduction.solutions(basis)
            if found is not None:
                return found
    hypergeometric = hypergeometric_third_order(coefficients, x)
    if hypergeometric is not None:
        return hypergeometric
    if root is not None:
        return None
    reduction_ = _gauge_reduction(L3)
    if reduction_ is None:
        return None
    basis = _second_order_basis(reduction_.second_order)
    if basis is None:
        return None
    return reduction_.solutions(basis)
