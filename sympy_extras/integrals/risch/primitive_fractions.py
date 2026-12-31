r"""Rational functions of a primitive monomial over an algebraic function
field: the integrands of :mod:`.algebraic_primitive` with a logarithm, an
arc-tangent or an inverse trigonometric or hyperbolic function in a
denominator with constant coefficients (``sqrt(x**3 + 1)/log(x)``,
``1/(sqrt(x**4 + 1)*(atan(x)**2 + 1))``).

Let `E` be the field of the radicals of the integrand (an algebraic
function field over `\mathbb{Q}`, regular), `\theta_1, \ldots, \theta_n`
the functions of :class:`~.algebraic_primitive._Tower` (primitive monomials
over `E`, algebraically independent, `D\theta_j = \eta_j \in E`) and
`K = E(\theta_j, j \ne k)`. The integrand is `f = N/V` with `N \in
E[\theta_1, \ldots, \theta_n]` and `V \in \mathbb{Q}[\theta_k]`, a
polynomial with rational coefficients in one of the functions, `\theta =
\theta_k` (the others in the numerator only). This is Bronstein's
algorithm for a primitive monomial `\theta` over `K` [Bronstein]_
(chapter 5), in which the polynomials with constant coefficients are the
easy case: a squarefree `W \in \mathbb{Q}[\theta]` is normal (`DW = \eta
W'(\theta)` and `\gcd(W, W') = 1` over `\mathbb{Q}`), the Bezout
identities are over `\mathbb{Q}`, and every division is by `W` or by
`\eta`.

1. *Polynomial part and partial fractions* over the squarefree
   factorisation `V = c \prod_i V_i^i` in `\mathbb{Q}[\theta]`: `N/V = P +
   \sum_i A_i/V_i^i`, linear in the coefficients of `N`.
2. *Hermite reduction* [Bronstein]_ (section 5.3), for `A/W^m`, `m \ge 2`:
   with `sW + tW' = 1` over `\mathbb{Q}`, `T' = A t \bmod W`, `T =
   T'/\eta` and `S = (A - T' W')/W` (an exact division: `A - T'W' \equiv A
   (1 - tW') \equiv 0`), `A = SW + T\,DW` and `A/W^m = D\left(\frac{-T}{(m
   - 1)W^{m - 1}}\right) + \frac{S + DT/(m - 1)}{W^{m - 1}}`.
3. *Residue criterion* [Bronstein]_ (theorem 5.6.1, the primitive case of
   [Rothstein]_, [Trager76]_): the simple part `h = R/W` (`W` squarefree,
   `\deg R < \deg W`) has the residues `R(c)/(\eta W'(c))` at the roots `c`
   of `W`; if one of them is not a constant, `h + p` has no elementary
   integral for any `p \in K[\theta]`, and neither has `f`. They are all
   constants exactly when `R/\eta` has constant coefficients (Lagrange's
   interpolation through the roots, `\deg R < \deg W`), which the
   coordinates of the coefficients of `R` and of `\eta` in a basis of `E`
   over `\mathbb{Q}(x)` decide (linear algebra over `\mathbb{Q}`). Then `h =
   \eta C(\theta)/W(\theta)` with `C \in \mathbb{Q}[\theta]` and `\int h =
   \int C(u)/W(u)\,du` at `u = \theta`: logarithms and arc-tangents of
   polynomials in `\theta` (:func:`~.rationaltools.ratint`).
4. *The polynomial part* `P \in E[\theta_1, \ldots, \theta_n]` goes to the
   polynomial reduction of :mod:`.algebraic_primitive`: `\int f` is
   elementary exactly when `\int P` is.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.core.function import diff
>>> from sympy_extras.functions import log, sqrt
>>> from sympy_extras.integrals.risch.algebraic_primitive import integrate_primitive_over_curve
>>> x = symbols('x')
>>> integrate_primitive_over_curve(diff(sqrt(x**3 + 1)/log(x), x), x)
(sqrt(x**3 + 1)/log(x), 0)
>>> integrate_primitive_over_curve(sqrt(x**3 + 1)/log(x), x)
(0, Integral(sqrt(x**3 + 1)/log(x), x))

What is not done: denominators with coefficients which are not rational
numbers (``1/(x + log(x))`` over an algebraic base: the gcds in
`E[\theta]` and the normal and special parts), and two functions in
denominators (refused by :mod:`.algebraic_primitive`).

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: section 5.3 (Hermite
   reduction), section 5.6 (the residue criterion, theorem 5.6.1), section
   5.8 (the primitive case); the base field is any differential field of
   characteristic zero, here an algebraic function field.
.. [Rothstein] M. Rothstein, *Aspects of symbolic integration and
   simplification of exponential and primitive functions*, PhD thesis,
   University of Wisconsin, 1976.
.. [Trager76] B. M. Trager, *Algebraic factoring and rational function
   integration*, SYMSAC 1976.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Final, Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import diff
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy
from sympy_extras.polys.densearith import dup_mul, dup_quo
from sympy_extras.polys.densetools import dup_diff
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.euclidtools import dup_gcdex
from sympy_extras.polys.sqfreetools import dup_sqf_list
from .algebraic_primitive import (_Polynomial, _Refused, _Tower, _add, _coordinates, _equations,
                                  _irrational_constants, _number, _product, _scaled, _solve, _split)

__all__ = ['integrate_fraction']

_ZERO: Final[Expr] = Integer(0)

#: a polynomial over the rationals in the function theta_k, highest degree first
_Dense = list[Fraction]


def _strip(p: _Dense) -> _Dense:
    i = 0
    while i < len(p) and not p[i]:
        i += 1
    return p[i:]


def _theta(q: _Dense, k: int, n: int) -> _Polynomial:
    """``q(theta_k)`` as a polynomial in the ``n`` functions."""
    result: _Polynomial = {}
    degree = len(q) - 1
    for i, c in enumerate(q):
        if c:
            result[tuple(degree - i if j == k else 0 for j in range(n))] = _number(c)
    return result


def _times(p: _Polynomial, q: _Dense, k: int, n: int) -> _Polynomial:
    return _product(p, _theta(q, k, n))


def _divmod(p: _Polynomial, w: _Dense, k: int, n: int) -> tuple[_Polynomial, _Polynomial]:
    """``(q, r)`` with ``p == q*w(theta_k) + r`` and ``r`` of degree below
    that of ``w`` in ``theta_k``: the long division, coefficient by
    coefficient (the coefficients of ``p`` in ``theta_k`` are polynomials
    in the other functions)."""
    parts = _split(p, k)
    degree = len(w) - 1
    lead = w[0]
    quotient: _Polynomial = {}
    while parts:
        top = max(parts)
        if top < degree:
            break
        c = parts.pop(top)
        factor = _scaled(c, _number(1 / lead))
        shift = top - degree
        quotient = _add(quotient, _shifted(factor, k, shift))
        for i, a in enumerate(w[1:], start=1):
            if not a:
                continue
            e = top - i
            merged = _add(parts.get(e, {}), _scaled(factor, _number(-a)))
            if merged:
                parts[e] = merged
            else:
                parts.pop(e, None)
    remainder: _Polynomial = {}
    for e, c in parts.items():
        remainder = _add(remainder, _shifted(c, k, e))
    return quotient, remainder


def _shifted(p: _Polynomial, k: int, e: int) -> _Polynomial:
    """``p`` (free of ``theta_k``) times ``theta_k**e``."""
    return {tuple(a + e if j == k else a for j, a in enumerate(m)): c for m, c in p.items()}


def _derivative(p: _Polynomial, tower: _Tower) -> _Polynomial:
    """``Dp``: the derivatives of the coefficients and ``D theta_j == eta_j``."""
    result: _Polynomial = {}
    for m, c in p.items():
        result = _add(result, {m: diff(c, tower.x)})
        for j, e in enumerate(m):
            if e:
                lowered = tuple(a - 1 if i == j else a for i, a in enumerate(m))
                result = _add(result, {lowered: mul(Integer(e), c, tower.etas[j])})
    return result


def _expr(p: _Polynomial, tower: _Tower) -> Expr:
    return tower.expr(p) if p else _ZERO


def _partial_fractions(p: _Polynomial, factors: list[tuple[_Dense, int]], k: int, n: int
                       ) -> list[tuple[_Polynomial, _Dense, int]]:
    """``p/prod(w**i)`` (the ``w`` coprime, ``p`` of a lower degree in
    ``theta_k``) as ``sum(A/w**i)``: by the Bezout identities ``s*U + t*W
    == 1`` of ``W == w**i`` and ``U`` the product of the others."""
    pieces: list[tuple[_Polynomial, _Dense, int]] = []
    rest = p
    others: _Dense = [Fraction(1)]
    for w, i in factors:
        power: _Dense = [Fraction(1)]
        for _ in range(i):
            power = dup_mul(power, w, QQ)
        others = dup_mul(others, power, QQ)
    for index, (w, i) in enumerate(factors):
        W: _Dense = [Fraction(1)]
        for _ in range(i):
            W = dup_mul(W, w, QQ)
        U = dup_quo(others, W, QQ)
        if index == len(factors) - 1:
            pieces.append((rest, w, i))
            break
        # rest/(U*W) == rest*t/W + rest*s/U with s*U + t*W == 1
        s, t, h = dup_gcdex(U, W, QQ)
        if h != [Fraction(1)]:
            raise _Refused("the factors of the denominator are not coprime")
        _, A = _divmod(_times(rest, s, k, n), W, k, n)
        _, B = _divmod(_times(rest, t, k, n), U, k, n)
        pieces.append((A, w, i))
        rest = B
        others = U
    return pieces


def _constant_multiple(c: Expr, eta: Expr, tower: _Tower) -> Optional[Fraction]:
    """The rational ``q`` with ``c == q*eta``, or ``None`` when there is none
    (``c`` and ``eta`` in `E`, whose constants are the rationals)."""
    if c == _ZERO:
        return Fraction(0)
    if _irrational_constants(c) or _irrational_constants(eta):
        # (a residue sqrt(2) would be a constant which the linear algebra
        # over the rationals misses)
        raise _Refused("irrational constants in the residue %s/%s" % (c, eta))
    coordinates = _coordinates([c, eta], tower.x)
    rows, rhs = _equations(coordinates[0], coordinates[1:])
    solution, _ = _solve(rows, rhs, 1)
    return None if solution is None else solution[0]


def integrate_fraction(tower: _Tower, k: int, numerator: _Polynomial, denominator: _Dense
                       ) -> tuple[Expr, Expr]:
    """``(A, h)`` with ``numerator/denominator(theta_k) == A' + h``, ``A``
    elementary and ``h`` zero or proved to have no elementary integral
    (see the module docstring), with the user's functions; ``_Refused``
    when it is not decided."""
    from .rationaltools import ratint
    n = len(tower.nodes)
    eta = tower.etas[k]
    denominator = _strip(denominator)
    polynomial, proper = _divmod(numerator, denominator, k, n)
    content, factors = dup_sqf_list(denominator, QQ)
    if not factors:
        raise _Refused("a constant denominator")
    proper = _scaled(proper, _number(1 / content))
    hermite: list[Expr] = []
    simple: list[tuple[_Polynomial, _Dense]] = []
    pieces = _partial_fractions(proper, factors, k, n) if proper else []
    for A, w, m in pieces:
        dw = dup_diff(w, 1, QQ)
        s, t, h = dup_gcdex(w, dw, QQ)
        if h != [Fraction(1)]:
            raise _Refused("a factor %s of the denominator is not squarefree" % (w,))
        node = tower.nodes[k]
        W = add(*[mul(_number(c), pow(node, Integer(len(w) - 1 - i))) for i, c in enumerate(w) if c])
        while m > 1:
            _, Tp = _divmod(_times(A, t, k, n), w, k, n)
            S, zero = _divmod(_add(A, _scaled(_times(Tp, dw, k, n), Integer(-1))), w, k, n)
            if zero:
                raise _Refused("the Hermite reduction left a remainder")
            T = _scaled(Tp, pow(eta, Integer(-1)))
            hermite.append(mul(Rational(-1, m - 1), _expr(T, tower), pow(W, Integer(1 - m))))
            A = _add(S, _scaled(_derivative(T, tower), Rational(1, m - 1)))
            m -= 1
        q, r = _divmod(A, w, k, n)
        polynomial = _add(polynomial, q)
        if r:
            simple.append((r, w))
    logarithmic: list[Expr] = []
    rest: list[Expr] = []
    u = Dummy('u')
    for r, w in simple:
        coefficients: _Dense = [Fraction(0)] * (len(w) - 1)
        constant = True
        for e, c in _split(r, k).items():
            if set(c) != {(0,) * n}:
                # a coefficient with the other functions: not a constant
                constant = False
                break
            q_e = _constant_multiple(c[(0,) * n], eta, tower)
            if q_e is None:
                constant = False
                break
            coefficients[len(coefficients) - 1 - e] = q_e
        if not constant:
            # a residue R(c)/(eta*W'(c)) is not a constant [Bronstein, 5.6.1]
            rest.append(mul(_expr(r, tower), pow(add(*[mul(_number(c), pow(tower.nodes[k], Integer(len(w) - 1 - i)))
                                                       for i, c in enumerate(w) if c]), Integer(-1))))
            continue
        C = add(*[mul(_number(c), pow(u, Integer(len(coefficients) - 1 - i))) for i, c in enumerate(coefficients)
                  if c])
        Wu = add(*[mul(_number(c), pow(u, Integer(len(w) - 1 - i))) for i, c in enumerate(w) if c])
        rule: dict[Basic, Basic] = {u: tower.nodes[k]}
        logarithmic.append(as_expr(ratint((C, Wu), u)._xreplace_evaluated(rule)))
    q_poly, h_poly = tower.integrate(n, polynomial, []) if polynomial else ({}, {})
    answer = add(*hermite, *logarithmic, _expr(q_poly, tower))
    remainder = add(*rest, _expr(h_poly, tower))
    return answer, remainder
