r"""Integer points on plane curves of positive genus: Mordell's equation
``y**2 = x**3 + k`` (and the cubics which reduce to it), the equations to
which Runge's method applies, curves whose real points are bounded, and
binary forms in disguise.

Every answer is complete, with the reason written below; an equation which
none of the methods covers raises ``NotImplementedError``.

**Mordell's equation** ``y**2 = x**3 + k``, ``k != 0`` (:func:`mordell`).
For a solution ``(x, y)`` the binary cubic form
``F_{x,y} = X**3 - 3*x*X*Y**2 + 2*y*Y**3`` has discriminant ``-108*k``,
middle coefficients divisible by 3 (a *classical* form) and
``F_{x,y}(1, 0) = 1``; ``x`` is the value at ``(1, 0)`` of its Hessian
divided by 9. Conversely, if ``F`` is a classical form of discriminant
``-108*k`` and ``F(u, v) = 1``, a matrix of ``SL_2(Z)`` with first column
``(u, v)``, followed by the translation ``X -> X + s*Y`` which removes the
term in ``X**2*Y``, turns ``F`` into some ``F_{x,y}``, and ``x = H(u,
v)/9`` for the Hessian ``H`` of ``F`` (a covariant). Hence the solutions
are the ``(H(u, v)/9, +-sqrt(x**3 + k))`` for ``F`` in a set of
representatives of the ``SL_2(Z)``-classes of classical forms of
discriminant ``-108*k`` and ``(u, v)`` the solutions of the Thue equation
``F(u, v) = 1`` (:func:`~sympy_extras.solvers.thue_equation.thue` when
``F`` is irreducible; a linear factor ``L`` gives the lines ``L = +-1``),
Mordell's reduction [Mordell]_. The representatives
(:func:`reduced_cubic_forms`) are found from the reduction theory of
binary cubic forms (Hermite, Mathews, Berwick; see [Cremona]_), with
bounds derived here:

* discriminant ``D > 0`` (three real roots): the Hessian ``H = (P, Q, R)``
  is positive definite of discriminant ``-3*D``, so every form is
  equivalent to one whose Hessian is reduced, ``|Q| <= P <= R``; then
  ``3*P**2 <= 4*P*R - Q**2 = 3*D``; from ``H`` and ``A`` the other
  coefficients follow, ``C = (B**2 - P)/(3*A)``, ``D' = (B*C - Q)/(9*A)``,
  and ``B`` is a root of ``P*B**2 - 3*A*Q*B + 9*A**2*R - P**2``, whose
  discriminant ``4*P**3 - 27*A**2*D`` bounds ``A``; ``A = 0`` gives
  ``B**2 = P``;
* ``D < 0`` (one real root ``theta``, complex roots ``phi``,
  ``conjugate(phi)``): every form is equivalent to one whose root ``phi``
  in the upper half plane lies in the fundamental domain ``|Re phi| <=
  1/2``, ``|phi| >= 1``; from ``|D| = 4*A**4*Im(phi)**2*|theta -
  phi|**4``: ``27*A**4 <= 16*|D|``, ``|theta - Re phi| <= (|D|/(3*A**4))**(1/4)``,
  ``Im(phi)**2 <= (|D|/(4*A**4))**(1/3)``, which bound ``B = -A*(theta +
  2*Re phi)`` and ``C = A*(2*theta*Re phi + |phi|**2)``; ``D'`` is a root of
  the discriminant, quadratic in it. The forms found are kept when their
  root ``phi`` is in the fundamental domain, which is decided exactly
  from the signs of the cubic at rational points. ``A = 0`` gives
  ``Y*(B*X**2 + C*X*Y + D'*Y**2)`` with a reduced definite quadratic.

The Thue solver works in the order ``Z[a0*theta]`` (``a0`` the leading
coefficient), whose units it looks for up to a logarithm of 64: each form is
first replaced by an equivalent one with a small leading coefficient
``F(u, v)``. When that fails and the form has one real root, the
fundamental unit and the elements of the norm are found by a walk along the
units (:func:`_walk_along_units`, Voronoi's chain of relative minima done
with LLL), up to a logarithm of 236, beyond which the floating point
constants of the solver's reduction step overflow; then
``NotImplementedError`` (for instance ``k = 278``, ``1000``, and about half
of the ``k`` near 1000 which the first search does not solve).

**Cubics.** ``alpha*u**2 + beta(v)*u + gamma(v) = 0`` with ``alpha`` a
nonzero integer becomes ``W**2 = g(v)`` with ``W = 2*alpha*u + beta(v)``
and ``g = beta**2 - 4*alpha*gamma``. For a cubic ``g = a*v**3 + b*v**2 +
c*v + d`` with ``b**2 = 3*a*c``, ``g = a*(v + e)**3 + k0``; the
substitutions ``X = nu*(s*v + r)``, ``Y = mu*s**2*W`` (``e = r/s``,
``a*s*mu**2 = nu**3``) give Mordell's equation, and the solutions are
mapped back with their congruence conditions. When ``alpha`` is a
polynomial ``alpha(v)``, ``W = 2*alpha(v)*u + beta(v)`` and ``u`` is kept
where ``2*alpha(v)`` divides ``W - beta(v)`` (finite sets of ``(v, W)``
only); at the integer roots of ``alpha`` the equation is linear in ``u``.

**Square factors** (curves of genus 0, :func:`_root_points`). With ``g =
h**2*k`` (``k`` squarefree), a solution with ``h(v) != 0`` has ``k(v) =
(W/h(v))**2``, the square of a rational number which is an integer, so
``W = z*h(v)`` with ``z**2 = k(v)``; the others are the integer roots of
``h`` with ``W = 0``. For ``k`` linear ``v = (n**2 - k0)/k1``, ``W =
n*h(v)`` is a family (the node ``y**2 = x**2*(x + 1)`` gives ``(n**2 - 1,
n**3 - n)``, the cusp ``y**2 = x**3`` gives ``(n**2, n**3)``), restricted to
the residues of ``n`` where the values are integers; for a constant ``k =
r**2`` the families ``W = +-r*h(n)``; for a quadratic ``k`` the solver of
binary quadratic equations when the solutions are finitely many (Pell's
families are refused); for a cubic or a higher degree the methods below.
A point which lies on a family is not listed apart (the double point of the
node is ``n = 1``).

**Rational points of order 2** (:func:`_two_torsion_points`): a cubic
``k = (q*v - r)*k2(v)`` with a rational root. A prime dividing ``q*v - r``
and ``k2(v)`` divides ``R = q**2*k2(r/q)``, so ``q*v - r = delta*s**2``
and ``k2(v) = delta*w**2`` with ``delta`` a squarefree divisor of ``R``
(with a sign), and ``(q*w)**2 = P_delta(s) = A*s**4 + B*s**2 + R/delta``.
For ``A`` negative or a square these quartics are solved by the sign or by
Runge's method; for ``A`` positive and not a square, by a local test
modulo small numbers or by :func:`_even_quartic_points`: ``X = 2*A*s**2 +
B`` and ``Y = 2*w`` solve ``X**2 - A*Y**2 = B**2 - 4*A*C``, whose solutions
are ``+-(X1 + Y1*sqrt(A))*eps**rho*(p + q*sqrt(A))**2`` (the fundamental
solutions, ``rho`` in ``{0, 1}``, ``p**2 - A*q**2 = 1``); the rational part
gives a ternary quadratic form in ``(p, q, s)``, whose zeros are families
``k*(F1, F2, F3)(m, n)`` (:func:`~sympy_extras.solvers.conics.cone_families`),
and ``p**2 - A*q**2 = 1`` becomes the quartic Thue equation ``F1**2 -
A*F2**2 = 1`` (:func:`_form_points_one`). This route runs under the time
limit of the settings, after which it gives up. The cubics without a
rational root (``y**2 = x**3 + x + 1``) need elliptic logarithms or the
class groups of cubic fields and raise ``NotImplementedError``.

**Linear in one unknown** (:func:`_linear_route`): ``alpha(v)*u +
beta(v) = 0``. For a constant ``alpha`` the families ``(n, -beta(n)/alpha)``
at the residues of ``n`` where the value is an integer; otherwise
``alpha(v)`` divides ``beta(v)`` and hence their resultant ``N``, an
integer combination of the two, and ``v`` is an integer root of one of the
``alpha - d``, ``d`` dividing ``N``.

**Runge's method** for ``Z**m = F(x)`` (:func:`superelliptic`), when some
``m1 >= 2`` divides ``m`` and ``deg F`` and the leading coefficient of
``F`` is an ``m1``-th power: ``F = P**m1 + R`` with ``P`` the polynomial
part of ``F**(1/m1)`` at infinity and ``deg R < deg F - deg P``. With
``delta`` the common denominator of ``P``, ``Pt = delta*P`` and ``Rt =
delta**m1*R``, a solution gives ``Y = Z**(m/m1)`` and ``(delta*Y)**m1 -
Pt(x)**m1 = Rt(x)``. Either ``Rt(x) = 0`` or ``delta*Y != +-Pt(x)``,
and then ``|Pt(x)|**(m1 - 1) <= K*|Rt(x)|`` (``K = 1`` for an even
``m1``, since ``|a**m1 - b**m1| >= max(a, b)**(m1 - 1)`` for distinct
``a, b >= 0``; ``K = 2**(m1 - 1)`` for an odd ``m1``, since
``(t**m1 - 1)/(t - 1) >= 2**(1 - m1)`` for every real ``t``). So ``x``
is a root of ``Rt`` or ``Pt(x)**(2*m1 - 2) <= K**2*Rt(x)**2``, which,
the degree of the left side being the larger, holds only between the
extreme real roots of the difference (isolated exactly). For an even
``m`` and a negative leading coefficient of even degree, ``F(x) >= 0``
holds only between the extreme real roots of ``F``. The equations
``c*(y + e)**m = f(x)`` (separated variables) are brought to this form.

**Bounded curves.** When the form of highest degree has no real zero, the
real points of the curve are bounded; the extreme abscissae of a compact
real curve are roots of the discriminant of the polynomial in ``y``
(the curve has a vertical tangent there), so ``x`` is bounded by the real
roots of the discriminant, and each ``x`` is solved for ``y``.

**Shifted forms.** ``P(x, y) = g(F(x - a, y - b))`` with ``F`` a binary
form and ``g`` a polynomial (``a, b`` rational, found from the terms of
the two highest degrees): no integer solutions when ``g`` has no rational
root; for a root ``r`` and ``deg F >= 3``, ``F(q*x - q*a, q*y - q*b) =
r*q**deg F`` (``q`` the denominator of ``a`` and ``b``) is a Thue
equation, solved by the binary form solver of
:mod:`~sympy_extras.solvers.diophantine`.

Every finite list of solutions is checked by substitution before it is
returned. :func:`diop_curve` is the entry point for an equation in two
unknowns; :func:`~sympy_extras.solvers.diophantine.diophantine` calls it
for the equations of two unknowns which are not a binary form plus a
constant.

Behaviour decisions (also in ``docs/conventions.md``): the families of
the curves of genus 0 (the cusp ``y**2 = x**3``, the node ``y**2 = x**2*(x
+ 1)``, the curves linear in one unknown) are written in the parameter
``t`` (or the ``param`` given), and a point on a family is not listed
apart; a curve of positive genus
which none of the methods covers raises ``NotImplementedError`` instead of
returning the solutions of a search in a box; a bound which asks to
examine more than :data:`ENUMERATION_LIMIT` values of ``x`` raises
``NotImplementedError`` too.

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine_curves import diop_curve, mordell
>>> x, y = symbols('x y', integer=True)
>>> mordell(-2)
[(3, -5), (3, 5)]
>>> sorted(diop_curve(y**2 - x**4 - x - 1))
[(-1, -1), (-1, 1), (0, -1), (0, 1)]
>>> sorted(diop_curve(y**3 - x**2 - 2*x))
[(-4, 2), (-2, 0), (-1, -1), (0, 0), (2, 2)]
>>> diop_curve(y**2 - x**3 - x**2)
{(t**2 - 1, t**3 - t)}
>>> sorted(diop_curve(y**2 - x*(x + 1)*(x + 2)))
[(-2, 0), (-1, 0), (0, 0)]

References
==========

.. [Mordell] L. J. Mordell, *Diophantine Equations*, Academic Press, 1969,
   chapter 26 (the equation ``y**2 = x**3 + k`` and binary cubic forms).
.. [Cremona] J. E. Cremona, *Reduction of binary cubic and quartic forms*,
   LMS Journal of Computation and Mathematics 2 (1999), 62-92.
.. [Runge] C. Runge, *Ueber ganzzahlige Lösungen von Gleichungen zwischen
   zwei Veränderlichen*, J. reine angew. Math. 100 (1887), 425-435; P. G.
   Walsh, *A quantitative version of Runge's theorem on Diophantine
   equations*, Acta Arithmetica 62 (1992), 157-172.
.. [GPZ] J. Gebel, A. Pethő, H. G. Zimmer, *On Mordell's equation*,
   Compositio Mathematica 110 (1998), 335-367 (the tables of solutions
   used by the tests).
.. [Smart] N. P. Smart, *The Algorithmic Resolution of Diophantine
   Equations*, Cambridge University Press, 1998, chapters VII-VIII (the
   descent through a rational point of order 2 and the reduction of
   ``w**2 = quartic`` to Thue equations).
.. [Nagell] T. Nagell, *Introduction to Number Theory*, Wiley, 1951,
   section 57 (the fundamental solutions of ``x**2 - D*y**2 = N``).
"""
from __future__ import annotations

from fractions import Fraction
from math import ceil, comb, exp, floor, gcd, isqrt, lcm, log, sqrt
from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.intfunc import igcdex, integer_nthroot
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow as power
from sympy_extras.core.symbol import Symbol
from sympy_extras.ntheory.factor_ import divisors, factorint
from sympy_extras.polys.densearith import dup_add, dup_div, dup_mul, dup_mul_ground, dup_pow, dup_sub
from sympy_extras.polys.densebasic import dup_strip
from sympy_extras.polys.densetools import dup_compose, dup_eval
from sympy_extras.polys.euclidtools import dup_resultant
from sympy_extras.polys.domains import QQ, ZZ
from sympy_extras.polys.factortools import dup_zz_factor
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rootisolation import dup_count_real_roots, dup_isolate_real_roots
from sympy_extras.solvers.diophantine import DiophantineEquation, Solution, _parameter, _solve
from sympy_extras.settings import settings
from sympy_extras._timeout import attempt as within_time_limit
from sympy_extras.solvers.thue_equation import (OrderElement, ThueEquation, _normalized, _Order, at_precision, lll,
                                                 short_vectors)

__all__ = ['CubicForm', 'cubic_discriminant', 'cubic_hessian', 'reduced_cubic_forms', 'mordell', 'superelliptic',
           'diop_curve', 'solve_curve', 'ENUMERATION_LIMIT']

#: the coefficients ``(A, B, C, D)`` of ``A*X**3 + B*X**2*Y + C*X*Y**2 + D*Y**3``
CubicForm = tuple[int, int, int, int]
#: an integer point
Point = tuple[int, int]
#: a polynomial in two unknowns: the coefficients by the exponents of the first and of the second
Terms = dict[tuple[int, int], int]
#: the same with rational coefficients
RationalTerms = dict[tuple[int, int], Fraction]

#: the largest number of values of ``x`` which a bound may ask to examine
ENUMERATION_LIMIT: Final = 2_000_000
#: the largest period of the integrality conditions of a family
_PERIOD_LIMIT: Final = 10_000


# ---------------------------------------------------------------------------
# small helpers

def _sign(a: int) -> int:
    return (a > 0) - (a < 0)


def _nth_root(n: int, m: int) -> Optional[int]:
    """The integer ``b`` with ``b**m == n`` (the nonnegative one for an
    even ``m``), ``None`` when there is none."""
    if n >= 0:
        r, exact = integer_nthroot(n, m)
        return r if exact else None
    if m % 2 == 0:
        return None
    r, exact = integer_nthroot(-n, m)
    return -r if exact else None


def _all_nth_roots(n: int, m: int) -> list[int]:
    """Every integer ``z`` with ``z**m == n``."""
    r = _nth_root(n, m)
    if r is None:
        return []
    return sorted({r, -r}) if m % 2 == 0 else [r]


def _integer_roots(f: Sequence[int]) -> list[int]:
    """The integer roots of a nonzero polynomial with integer coefficients
    (dense, highest degree first)."""
    g = dup_strip(list(f), ZZ)
    if not g:
        raise ValueError('the zero polynomial has every integer as a root')
    if len(g) == 1:
        return []
    _, factors = dup_zz_factor(g, ZZ)
    # the factors are primitive with a positive leading coefficient
    return sorted(-h[1] for h, _ in factors if len(h) == 2 and h[0] == 1)


def _rational_roots(f: Sequence[Fraction]) -> list[Fraction]:
    """The rational roots of a nonzero polynomial with rational
    coefficients."""
    g = dup_strip(list(f), QQ)
    if len(g) < 2:
        return []
    common = lcm(*(c.denominator for c in g))
    _, factors = dup_zz_factor([int(c*common) for c in g], ZZ)
    return sorted(Fraction(-h[1], h[0]) for h, _ in factors if len(h) == 2)


def _real_root_range(f: Sequence[int]) -> Optional[tuple[int, int]]:
    """Integers ``lo <= hi`` with every real root of ``f`` in ``[lo, hi]``;
    ``None`` when ``f`` has no real root."""
    intervals = dup_isolate_real_roots([Fraction(c) for c in dup_strip(list(f), ZZ)])
    if not intervals:
        return None
    lo = min(a for (a, _), _ in intervals)
    hi = max(b for (_, b), _ in intervals)
    return floor(lo), ceil(hi)


def _check_size(lo: int, hi: int, what: str) -> None:
    if hi - lo + 1 > ENUMERATION_LIMIT:
        raise NotImplementedError('%s asks to examine the %d integers of [%d, %d], more than ENUMERATION_LIMIT'
                                  % (what, hi - lo + 1, lo, hi))


def _evaluate(terms: Terms, x: int, y: int) -> int:
    return sum(c*x**i*y**j for (i, j), c in terms.items())


def _column(terms: Terms, j: int) -> list[int]:
    """The coefficient of ``u**j`` (``u`` the second unknown) as a dense
    polynomial in the first."""
    degrees = [i for (i, k) in terms if k == j]
    if not degrees:
        return []
    top = max(degrees)
    return dup_strip([terms.get((i, j), 0) for i in range(top, -1, -1)], ZZ)


def _swapped(terms: Terms) -> Terms:
    return {(j, i): c for (i, j), c in terms.items()}


def _content(values: Sequence[int]) -> int:
    g = 0
    for v in values:
        g = gcd(g, v)
    return g


def _square_part(n: int) -> int:
    """The largest ``s > 0`` with ``s**2`` dividing ``n != 0``."""
    s = 1
    for p, e in factorint(abs(n)).items():
        if p > 0:
            s *= p**(e//2)
    return s


# ---------------------------------------------------------------------------
# binary cubic forms

def cubic_discriminant(form: CubicForm) -> int:
    """The discriminant ``B**2*C**2 - 4*A*C**3 - 4*B**3*D - 27*A**2*D**2 +
    18*A*B*C*D`` of ``A*X**3 + B*X**2*Y + C*X*Y**2 + D*Y**3``.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine_curves import cubic_discriminant
    >>> cubic_discriminant((1, 0, -3, 2)), cubic_discriminant((1, 0, 0, 2))
    (0, -108)
    """
    a, b, c, d = form
    return b*b*c*c - 4*a*c**3 - 4*b**3*d - 27*a*a*d*d + 18*a*b*c*d


def cubic_hessian(form: CubicForm) -> tuple[int, int, int]:
    """The Hessian ``(B**2 - 3*A*C, B*C - 9*A*D, C**2 - 3*B*D)`` of the
    form, the coefficients of a quadratic form covariant under
    ``SL_2(Z)``, of discriminant ``-3`` times that of the cubic.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine_curves import cubic_hessian
    >>> cubic_hessian((1, 0, -6, 6))
    (18, -54, 36)
    """
    a, b, c, d = form
    return (b*b - 3*a*c, b*c - 9*a*d, c*c - 3*b*d)


def _forms_with_hessian(P: int, Q: int, R: int, D: int) -> list[CubicForm]:
    """The forms of discriminant ``D > 0`` whose Hessian is ``(P, Q, R)``,
    ``P > 0``."""
    found: list[CubicForm] = []
    root = isqrt(P)
    if root*root == P:
        # A = 0: P = B**2, Q = B*C, R = C**2 - 3*B*D
        for B in (root, -root):
            if Q % B == 0:
                C = Q//B
                if (C*C - R) % (3*B) == 0:
                    found.append((0, B, C, (C*C - R)//(3*B)))
    for size in range(1, isqrt(4*P**3//(27*D)) + 1):
        for A in (size, -size):
            # P*B**2 - 3*A*Q*B + 9*A**2*R - P**2 = 0
            disc = 9*A*A*Q*Q - 4*P*(9*A*A*R - P*P)
            if disc < 0:
                continue
            s = isqrt(disc)
            if s*s != disc:
                continue
            for numerator in {3*A*Q + s, 3*A*Q - s}:
                if numerator % (2*P):
                    continue
                B = numerator//(2*P)
                if (B*B - P) % (3*A):
                    continue
                C = (B*B - P)//(3*A)
                if (B*C - Q) % (9*A):
                    continue
                found.append((A, B, C, (B*C - Q)//(9*A)))
    return [f for f in found if cubic_hessian(f) == (P, Q, R) and cubic_discriminant(f) == D]


def _positive_forms(D: int, classical: bool) -> list[CubicForm]:
    """Forms of discriminant ``D > 0`` with a reduced Hessian."""
    step = 9 if classical else 1
    forms: list[CubicForm] = []
    for P in range(step, isqrt(D) + 1, step):
        for Q in range(-P, P + 1, step):
            numerator = 3*D + Q*Q
            if numerator % (4*P):
                continue
            R = numerator//(4*P)
            if R < P or R % step:
                continue
            for form in _forms_with_hessian(P, Q, R, D):
                if not classical or (form[1] % 3 == 0 and form[2] % 3 == 0):
                    forms.append(form)
    return forms


def _below(form: CubicForm, t: Fraction) -> int:
    """The sign of ``t - theta`` for the only real root ``theta`` of
    ``A*X**3 + B*X**2 + C*X + D`` (``A != 0``, negative discriminant)."""
    a, b, c, d = form
    value = ((a*t + b)*t + c)*t + d
    return _sign(a)*((value > 0) - (value < 0))


def _is_reduced_negative(form: CubicForm) -> bool:
    """Whether the complex root ``phi`` of a form of negative discriminant
    with ``A != 0`` lies in ``|Re phi| <= 1/2``, ``|phi| >= 1``."""
    a, b, c, d = form
    # 2*Re(phi) = -B/A - theta
    middle = Fraction(-b, a)
    if _below(form, middle - 1) > 0 or _below(form, middle + 1) < 0:
        return False
    if d == 0:
        # theta = 0 and |phi|**2 = C/A
        return Fraction(c, a) >= 1
    # theta*|phi|**2 = -D/A, of the sign of theta
    product = Fraction(-d, a)
    if product > 0:
        return _below(form, product) >= 0
    return _below(form, product) <= 0


def _multiples(bound: int, step: int) -> range:
    """The multiples of ``step`` in ``[-bound, bound]``."""
    return range(-(bound//step)*step, bound + 1, step)


def _negative_forms(N: int, classical: bool) -> list[CubicForm]:
    """Forms of discriminant ``-N < 0`` whose complex root is in the
    fundamental domain."""
    step = 3 if classical else 1
    forms: list[CubicForm] = []
    # A = 0: Y*(B*X**2 + C*X*Y + D*Y**2) with |C| <= |B| <= |D|, N = B**2*(4*B*D - C**2)
    size = step
    while 3*size**4 <= N:
        if N % (size*size) == 0:
            M = N//(size*size)
            for B in (size, -size):
                for C in _multiples(size, step):
                    if (M + C*C) % (4*B) == 0:
                        D = (M + C*C)//(4*B)
                        if abs(D) >= size:
                            forms.append((0, B, C, D))
        size += step
    size = 1
    while 27*size**4 <= 16*N:
        T = (N/(3*size**4))**0.25
        E = (N/(4*size**4))**(1/3)
        bmax = int(size*(T + 1.5)) + 2
        cmax = int(size*(0.75 + T + E)) + 2
        for A in (size, -size):
            qa = -27*A*A
            for B in _multiples(bmax, step):
                for C in _multiples(cmax, step):
                    # the discriminant, quadratic in D, equals -N
                    qb = 18*A*B*C - 4*B**3
                    qc = B*B*C*C - 4*A*C**3 + N
                    disc = qb*qb - 4*qa*qc
                    if disc < 0:
                        continue
                    s = isqrt(disc)
                    if s*s != disc:
                        continue
                    for numerator in {-qb + s, -qb - s}:
                        if numerator % (2*qa) == 0:
                            form = (A, B, C, numerator//(2*qa))
                            if _is_reduced_negative(form):
                                forms.append(form)
        size += 1
    return [f for f in forms if cubic_discriminant(f) == -N]


def reduced_cubic_forms(discriminant: int, classical: bool = False) -> list[CubicForm]:
    """Binary cubic forms ``(A, B, C, D)`` with integer coefficients and the
    given nonzero discriminant, one at least in each class under
    ``SL_2(Z)`` (a class may have several on the boundary of the
    reduction domain; of those related by a matrix with entries -1, 0, 1
    the first is kept): for a positive discriminant those with a reduced
    Hessian, for a negative one those whose complex root ``phi`` in the
    upper half plane has ``|Re phi| <= 1/2`` and ``|phi| >= 1`` (see the
    module docstring for the bounds). With ``classical``, only the forms
    with ``B`` and ``C`` divisible by 3 (a set of forms stable under
    ``SL_2(Z)``).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine_curves import reduced_cubic_forms
    >>> reduced_cubic_forms(-23)
    [(1, -1, 2, -1), (1, 1, 2, 1), (0, -1, -1, -6)]
    >>> reduced_cubic_forms(-108, classical=True)
    [(1, -3, 3, -3), (1, 0, 3, 0), (1, 3, 3, 3)]
    """
    if discriminant == 0:
        raise ValueError('the forms of discriminant 0 have a repeated factor')
    if discriminant > 0:
        found = _positive_forms(discriminant, classical)
    else:
        found = _negative_forms(-discriminant, classical)
    # the forms with a small positive leading coefficient are kept first
    return _distinct_classes(sorted(set(found), key=lambda f: (f[0] <= 0, abs(f[0]), f)), (1,))


def _form_on_line(form: Sequence[int], p: int, q: int, r: int, s: int) -> list[int]:
    """``F(p + q*t, r + s*t)`` as a dense polynomial in ``t``."""
    n = len(form) - 1
    first = dup_strip([q, p], ZZ)
    second = dup_strip([s, r], ZZ)
    total: list[int] = []
    for i, coefficient in enumerate(form):
        term = dup_mul(dup_pow(first, n - i, ZZ), dup_pow(second, i, ZZ), ZZ)
        total = dup_add(total, dup_mul_ground(term, coefficient, ZZ), ZZ)
    return total


#: the matrices of GL_2(Z) with entries -1, 0, 1: they relate the forms found twice on the boundary
_SMALL_MATRICES: Final = [(p, q, r, s) for p in (-1, 0, 1) for q in (-1, 0, 1) for r in (-1, 0, 1)
                          for s in (-1, 0, 1) if p*s - q*r in (1, -1)]


def _transformed(form: CubicForm, p: int, q: int, r: int, s: int) -> CubicForm:
    """``F(p*X + q*Y, r*X + s*Y)``."""
    values = _form_on_line(form, q, p, s, r)
    values = [0]*(4 - len(values)) + values
    return (values[0], values[1], values[2], values[3])


def _distinct_classes(forms: Sequence[CubicForm], determinants: tuple[int, ...]) -> list[CubicForm]:
    """The forms less those equal to ``F(p*X + q*Y, r*X + s*Y)`` for a form
    ``F`` kept before and a matrix with entries -1, 0, 1 of determinant in
    ``determinants`` (each class keeps at least one form)."""
    kept: list[CubicForm] = []
    seen: set[CubicForm] = set()
    for form in forms:
        if form in seen:
            continue
        kept.append(form)
        for p, q, r, s in _SMALL_MATRICES:
            if p*s - q*r in determinants:
                seen.add(_transformed(form, p, q, r, s))
    return kept


def _locally_unsolvable(form: CubicForm) -> bool:
    """Whether ``F(u, v) = 1`` has no solution modulo 16, 81, 25, 49 or a
    prime ``p < 50`` dividing the discriminant (then it has no integer
    solution)."""
    D = cubic_discriminant(form)
    moduli = [16, 81] + [p*p if p < 8 else p for p in (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47) if D % p == 0]
    for m in moduli:
        residues = {sum(c*u**(3 - i)*v**i for i, c in enumerate(form)) % m for u in range(m) for v in range(m)}
        if 1 not in residues:
            return True
    return False


# ---------------------------------------------------------------------------
# Thue equations of complex cubic orders with large units

#: the scale of the rounded Minkowski coordinates in the walk along the units
_WALK_SCALE: Final = 10**20
#: the largest logarithm of a fundamental unit looked for by the walk: the
#: Thue solver keeps ``exp(3*(log|eta| + c))`` as a float in its reduction
#: step, which overflows beyond about 236
_WALK_LIMIT: Final = 240


def _combine(coefficients: Sequence[int], elements: Sequence[OrderElement]) -> OrderElement:
    total = [0]*len(elements[0])
    for c, element in zip(coefficients, elements):
        if c:
            for i, v in enumerate(element):
                total[i] += c*v
    return tuple(total)


def _quotient(order: _Order, a: OrderElement, b: OrderElement) -> Optional[OrderElement]:
    """``b/a`` when it lies in ``Z[alpha]``, exactly (the multiplication by
    ``a`` solved in the coordinates)."""
    n = order.n
    columns: list[OrderElement] = []
    power: OrderElement = tuple([1] + [0]*(n - 1))
    alpha: OrderElement = tuple([0, 1] + [0]*(n - 2))
    for _ in range(n):
        columns.append(order.multiply(a, power))
        power = order.multiply(power, alpha)
    rows = [[Fraction(columns[j][i]) for j in range(n)] + [Fraction(b[i])] for i in range(n)]
    for column in range(n):
        pivot = next((i for i in range(column, n) if rows[i][column]), None)
        if pivot is None:
            return None
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        rows[column] = [v/lead for v in rows[column]]
        for i in range(n):
            if i != column and rows[i][column]:
                factor = rows[i][column]
                rows[i] = [v - factor*w for v, w in zip(rows[i], rows[column])]
    if any(rows[i][n].denominator != 1 for i in range(n)):
        return None
    return tuple(int(rows[i][n]) for i in range(n))


def _walk_along_units(g: list[int], norm: int) -> tuple[OrderElement, list[OrderElement], float]:
    """The fundamental unit ``eta`` (with ``|sigma_1(eta)| > 1``) of
    ``Z[alpha]``, ``alpha`` a root of a monic cubic ``g`` with one real root
    (``sigma_1`` the real embedding, ``sigma_2`` a complex one), the
    elements of norm ``+-norm`` modulo the units, and
    ``log|sigma_1(eta)|``.

    An element ``beta`` with ``|sigma_1(beta)| = s e**l`` and
    ``|sigma_2(beta)| = s e**(-l/2)``, ``s = |N(beta)|**(1/3)``, is a vector
    of length at most ``sqrt(3) e**1.5 s`` of the Minkowski lattice scaled
    by ``e**-k`` on the real place and ``e**(k/2)`` on the complex one, for
    the integer ``k`` with ``k <= l < k + 1`` (a scaling of determinant
    one). For ``k = 0, 1, 2, ...`` the vectors of that length are
    enumerated completely (Fincke–Pohst) on a basis reduced by LLL and
    carried to the next ``k``, so that the rounded scaled coordinates keep
    the same number of digits however large the elements (the conjugates
    are computed at a precision growing with ``k``, enough for the
    cancellation in ``sigma_2``). The units therefore come in the order of
    their logarithms ``l >= 0`` and the first one is the fundamental unit;
    the walk goes on to ``k = l + 3``, beyond one period, so that it meets
    a member of every class of elements of the norm (each class has one
    with ``0 <= l < log|sigma_1(eta)|``). The elements are checked by their
    exact norms. ``NotImplementedError`` when no unit has a logarithm up to
    :data:`_WALK_LIMIT`.

    This is the classical search for the fundamental unit of a complex
    cubic field by the chain of its relative minima (Voronoi's algorithm,
    see H. Cohen, *A Course in Computational Algebraic Number Theory*,
    1993, section 6.4), done here with LLL and an enumeration."""
    order = _Order(g)
    size = abs(norm)**(1/3)
    radius = 1.01*sqrt(3)*exp(1.5)*max(1.0, size)*_WALK_SCALE
    identity: list[OrderElement] = [tuple(1 if i == j else 0 for j in range(3)) for i in range(3)]
    basis = identity
    units: list[tuple[float, OrderElement]] = []
    found: set[OrderElement] = set()
    candidates: list[tuple[float, OrderElement]] = []
    period: Optional[float] = None
    digits = 0
    margin = 60 + 3*len(str(max(abs(c) for c in g)))
    real = mpmath.mpf(0)
    imaginary = mpmath.mpc(0)
    k = 0
    while period is None or k <= period + 3:
        if k > _WALK_LIMIT:
            raise NotImplementedError('no unit of Z[alpha] with a logarithm up to %d' % _WALK_LIMIT)
        # sigma_2 of an element with coordinates of size e**k*|alpha|**2 is about e**(-k/2): 0.65*k digits
        # cancel, then the 20 of the scale and a margin for the size of the roots
        if int(0.7*k) + margin > digits:
            digits = int(0.7*k) + margin + 100
            with at_precision(digits):
                roots = [mpmath.mpc(r) for r in mpmath.polyroots(g, maxsteps=400, extraprec=4*digits)]
                real = min(roots, key=lambda r: abs(r.imag)).real
                imaginary = max(roots, key=lambda r: r.imag)
        with at_precision(digits):
            down = mpmath.exp(-mpmath.mpf(k))*_WALK_SCALE
            up = mpmath.exp(mpmath.mpf(k)/2)*_WALK_SCALE
            rows: list[list[int]] = []
            for i, element in enumerate(basis):
                first = sum((c*real**e for e, c in enumerate(element)), mpmath.mpf(0))
                second = sum((c*imaginary**e for e, c in enumerate(element)), mpmath.mpc(0))
                rows.append([int(mpmath.nint(first*down)), int(mpmath.nint(second.real*up)),
                             int(mpmath.nint(second.imag*up))] + [1 if i == j else 0 for j in range(3)])
            reduced = lll(rows)
            basis = [_combine(row[3:], basis) for row in reduced]
            for combination in short_vectors([row[:3] for row in reduced], radius, 200000):
                element = _combine(combination, basis)
                if not any(element) or element in found:
                    continue
                found.add(element)
                value = abs(order.norm(element))
                if value != 1 and value != abs(norm):
                    continue
                logarithm = float(mpmath.log(abs(sum((c*real**e for e, c in enumerate(element)), mpmath.mpf(0)))))
                if value == 1 and logarithm > 1e-6:
                    units.append((logarithm, element))
                    period = min(period, logarithm) if period is not None else logarithm
                if value == abs(norm):
                    candidates.append((logarithm - log(abs(norm))/3, element))
        k += 1
    if period is None:
        raise NotImplementedError('no unit found')
    eta = min(units)[1]
    inverse = order.inverse_unit(eta)
    # the member of each class with the logarithm in [-period/2, period/2]
    # (smaller heights, smaller constants in the bounds of the Thue solver)
    centred: list[tuple[float, OrderElement]] = []
    for logarithm, element in candidates:
        shift = int(round(logarithm/period))
        if shift > 0:
            element = order.multiply(element, order.power(inverse, shift))
        elif shift < 0:
            element = order.multiply(element, order.power(eta, -shift))
        centred.append((abs(logarithm - shift*period), element))
    representatives: list[OrderElement] = []
    for _, element in sorted(centred):
        if any(_quotient(order, other, element) is not None and _quotient(order, element, other) is not None
               for other in representatives):
            continue
        representatives.append(_normalized(element))
    return eta, representatives, period


class _WalkedThueEquation(ThueEquation):
    """A Thue equation of a cubic form with one real root whose units and
    elements of the norm are found by :func:`_walk_along_units` (the
    solver's own search stops at units of logarithm 64), at a precision
    fitted to the size of the unit."""

    def __init__(self, coefficients: Sequence[int], m: int) -> None:
        self.coefficients = [int(c) for c in coefficients]
        self.m = int(m)
        self.n = len(self.coefficients) - 1
        a0 = self.coefficients[0]
        if a0 == 0 or self.n != 3:
            raise ValueError('a cubic form with a nonzero leading coefficient is expected')
        self.a0 = a0
        self.g = [1] + [self.coefficients[i]*a0**(i - 1) for i in range(1, self.n + 1)]
        self.norm = a0**(self.n - 1)*self.m
        eta, representatives, logarithm = _walk_along_units(self.g, self.norm)
        precision = int(logarithm) + 80
        with at_precision(precision):
            self.order = _Order(self.g, precision)
            if self.order.r1 != 1:
                raise ValueError('a cubic form with one real root is expected')
            self.units = [_normalized(eta)]
            self.torsion = [(-1, 0, 0), (1, 0, 0)]
            self.representatives = representatives


def _thue_one(form: CubicForm) -> list[Point]:
    """The solutions of ``F(u, v) = 1`` for an irreducible form, by the Thue
    solver on equivalent forms ``G = F(u*X + q*Y, v*X + s*Y)`` with the
    smallest leading coefficients ``F(u, v)`` (the order ``Z[F(u, v)*theta]``
    of the solver has smaller units), tried in turn while the solver
    finds no units."""
    values: list[tuple[int, int, int]] = []
    for u in range(0, 5):
        for v in range(-4, 5):
            if gcd(u, v) == 1 and (u > 0 or v == 1):
                value = abs(sum(c*u**(3 - i)*v**i for i, c in enumerate(form)))
                values.append((value, u, v))
    values.sort()
    if _locally_unsolvable(form):
        return []
    failure: Optional[NotImplementedError] = None
    for attempt, (_, u, v) in enumerate(values[:5]):
        s, minus_q, _ = igcdex(u, v)
        q = -minus_q
        # u*s - q*v = 1
        G = _transformed(form, u, q, v, s)
        try:
            if attempt < 4:
                solutions = ThueEquation(list(G), 1).solve()
            elif cubic_discriminant(form) < 0:
                # the smallest leading coefficient again, with the walk along the units
                s, minus_q, _ = igcdex(values[0][1], values[0][2])
                u, v, q = values[0][1], values[0][2], -minus_q
                try:
                    solutions = _WalkedThueEquation(list(_transformed(form, u, q, v, s)), 1).solve()
                except OverflowError as error:
                    # the floating point constants of the reduction step, for a large unit
                    raise NotImplementedError('the fundamental unit is too large for the reduction step (%s)'
                                              % error)
            else:
                break
        except NotImplementedError as error:
            failure = error
            continue
        return [(u*X + q*Y, v*X + s*Y) for X, Y in solutions]
    raise NotImplementedError('the Thue equation %s = 1 is out of reach of the Thue solver: %s' % (form, failure))


def _values_one(form: CubicForm) -> list[Point]:
    """All ``(u, v)`` with ``F(u, v) = 1`` for a cubic form of nonzero
    discriminant."""
    a, b, c, d = form
    if _content(form) != 1:
        return []
    if a != 0:
        _, factors = dup_zz_factor([a, b, c, d], ZZ)
        linear = [f for f, _ in factors if len(f) == 2]
        if not linear:
            return _thue_one(form)
        alpha, beta = linear[0][0], linear[0][1]
    else:
        alpha, beta = 0, 1
    # F = (alpha*X + beta*Y)*G: alpha*u + beta*v = e, e = 1 or -1
    s, r, _ = igcdex(alpha, beta)
    points: list[Point] = []
    for e in (1, -1):
        u0, v0 = e*s, e*r
        values = _form_on_line(form, u0, beta, v0, -alpha)
        values = dup_sub(values, [1], ZZ)
        for t in _integer_roots(values):
            points.append((u0 + beta*t, v0 - alpha*t))
    return points


# ---------------------------------------------------------------------------
# Mordell's equation

def mordell(k: int) -> list[Point]:
    """All the integer solutions ``(x, y)`` of ``y**2 = x**3 + k``,
    ``k != 0``, sorted, by Mordell's reduction to the Thue equations
    ``F(u, v) = 1`` for the classical binary cubic forms of discriminant
    ``-108*k`` (see the module docstring for the proof of completeness).

    ``NotImplementedError`` when the Thue solver cannot treat one of the
    forms (a cubic field with a very large fundamental unit); ``ValueError``
    for ``k = 0`` (the solutions ``(t**2, t**3)``).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine_curves import mordell
    >>> mordell(1)
    [(-1, 0), (0, -1), (0, 1), (2, -3), (2, 3)]
    >>> [x for x, y in mordell(17) if y > 0]
    [-2, -1, 2, 4, 8, 43, 52, 5234]
    """
    if k == 0:
        raise ValueError('y**2 = x**3 has the infinitely many solutions (t**2, t**3)')
    points: set[Point] = set()
    # x = H(u, v)/9 is the same for F and F(p*X + q*Y, r*X + s*Y) at the transformed point, also for a
    # determinant -1 (the Hessian has weight 2), and y is taken with both signs
    for form in _distinct_classes(reduced_cubic_forms(-108*k, classical=True), (1, -1)):
        P, Q, R = cubic_hessian(form)
        for u, v in _values_one(form):
            h = P*u*u + Q*u*v + R*v*v
            x = h//9
            square = x**3 + k
            y = isqrt(square) if square >= 0 else -1
            if h % 9 or y < 0 or y*y != square:
                raise RuntimeError('the form %s at %s gives no solution of Mordell\'s equation' % (form, (u, v)))
            points.update({(x, y), (x, -y)})
    return sorted(points)


# ---------------------------------------------------------------------------
# y**2 = cubic

def _cube_multiplier(a: int) -> tuple[int, int]:
    """``(mu, nu)``, ``mu > 0`` least, with ``a*mu**2 == nu**3``."""
    mu, nu = 1, _sign(a)
    for p, e in factorint(abs(a)).items():
        if p < 2:
            continue
        f = e % 3
        mu *= p**f
        nu *= p**((e + 2*f)//3)
    return mu, nu


class _Cusp:
    """``W**2 = g(v)`` for a cubic ``g`` with a triple root: every
    integer solution is ``(v(n), W(n))`` for an integer ``n``, rational
    polynomials, at the ``n`` where both values are integers."""

    def __init__(self, v: list[Fraction], w: list[Fraction]) -> None:
        self.v: Final[list[Fraction]] = v
        self.w: Final[list[Fraction]] = w


def _cubic_points(g: Sequence[int]) -> Optional[list[Point] | _Cusp]:
    """All ``(v, W)`` with ``W**2 = g(v)`` for a cubic ``g`` with
    ``b**2 = 3*a*c`` (by Mordell's equation), or the parametrisation of a
    cusp; ``None`` for the other cubics."""
    s = _square_part(_content(g))
    a, b, c, d = (coefficient//(s*s) for coefficient in g)
    if b*b != 3*a*c:
        return None
    # g/s**2 = a*(v + e)**3 + k0, e = r/q
    e = Fraction(b, 3*a)
    r, q = e.numerator, e.denominator
    # (q**2*W/s)**2 = a*q*(q*v + r)**3 + K1
    a1 = a*q
    K1 = q**4*d - a*q*r**3
    mu, nu = _cube_multiplier(a1)
    k = mu*mu*K1
    scale = mu*q*q
    if k == 0:
        # Y**2 = X**3: X = n**2, Y = n**3; v = (n**2/nu - r)/q, W = s*n**3/scale
        v = [Fraction(1, nu*q), Fraction(0), Fraction(-r, q)]
        w = [Fraction(s, scale), Fraction(0), Fraction(0), Fraction(0)]
        return _Cusp(v, w)
    points: list[Point] = []
    for X, Y in mordell(k):
        if X % nu or Y % scale:
            continue
        X0 = X//nu
        if (X0 - r) % q:
            continue
        points.append(((X0 - r)//q, s*(Y//scale)))
    return points


def _families(polynomials: Sequence[list[Fraction]], t: Symbol) -> Optional[list[tuple[Expr, ...]]]:
    """The integer values of rational polynomials ``p_i(n)`` at the same
    integer ``n``: families ``(p_i(n0 + L*t))`` over the residues ``n0``
    modulo the period ``L`` of the integrality conditions; ``None`` when
    the period is too large."""
    period = lcm(*(c.denominator for p in polynomials for c in p))
    if period > _PERIOD_LIMIT:
        return None
    families: list[tuple[Expr, ...]] = []
    for n0 in range(period):
        if all(dup_eval(p, Fraction(n0), QQ).denominator == 1 for p in polynomials):
            family: list[Expr] = []
            for p in polynomials:
                shifted = dup_compose(p, [Fraction(period), Fraction(n0)], QQ)
                degree = len(shifted) - 1
                family.append(add(*[mul(Rational(c.numerator, c.denominator), power(t, degree - i))
                                    for i, c in enumerate(shifted) if c]))
            families.append(tuple(family))
    return families


# ---------------------------------------------------------------------------
# Runge's method: Z**m = F(x)

def _power_part(F: Sequence[int], m: int, b: int) -> tuple[list[Fraction], list[Fraction]]:
    """``(P, R)``: ``P`` of degree ``deg F/m`` with leading coefficient
    ``b`` (``b**m`` the leading coefficient of ``F``) and ``R = F - P**m``
    of degree less than ``deg F - deg P``."""
    n = len(F) - 1
    e = n//m
    P = [Fraction(b)] + [Fraction(0)]*e
    target = [Fraction(c) for c in F]
    lead = m*Fraction(b)**(m - 1)
    for j in range(1, e + 1):
        current = dup_pow(P, m, QQ)
        P[j] = (target[j] - current[j])/lead
    R = dup_strip(dup_sub(target, dup_pow(P, m, QQ), QQ), QQ)
    return P, R


def _runge_range(F: Sequence[int], m1: int, b: int) -> Optional[tuple[Optional[tuple[int, int]], list[int]]]:
    """The range of ``x`` outside which ``Y**m1 = F(x)`` has no solution
    but at the integer roots of ``R`` (also returned), or ``None`` when
    ``F`` is the ``m1``-th power of a polynomial."""
    P, R = _power_part(F, m1, b)
    if not R:
        return None
    delta = lcm(*(c.denominator for c in P))
    Pt = [int(c*delta) for c in P]
    Rt = [int(c*delta**m1) for c in R]
    K = 1 if m1 % 2 == 0 else 2**(m1 - 1)
    T = dup_sub(dup_pow(Pt, 2*(m1 - 1), ZZ), dup_mul_ground(dup_mul(Rt, Rt, ZZ), K*K, ZZ), ZZ)
    return _real_root_range(T), _integer_roots(Rt)


def _power_points(F: Sequence[int], m: int) -> Optional[list[Point]]:
    """All ``(x, Z)`` with ``Z**m = F(x)``, when Runge's method or the sign
    of ``F`` bounds ``x``; ``None`` otherwise."""
    G = dup_strip(list(F), ZZ)
    n = len(G) - 1
    if n < 1 or m < 2:
        return None
    lc = G[0]
    xs: Optional[tuple[int, int]]
    extra: list[int] = []
    if m % 2 == 0 and n % 2 == 0 and lc < 0:
        # F(x) >= 0 only between its extreme real roots
        xs = _real_root_range(G)
    else:
        found: Optional[tuple[Optional[tuple[int, int]], list[int]]] = None
        for m1 in sorted((d for d in divisors(m) if d >= 2 and n % d == 0), reverse=True):
            b = _nth_root(lc, m1)
            if b is None:
                continue
            found = _runge_range(G, m1, b)
            if found is None:
                # F is a power: the curve is reducible
                return None
            break
        if found is None:
            return None
        xs, extra = found
    candidates = set(extra)
    if xs is not None:
        _check_size(xs[0], xs[1], "Runge's bound")
        candidates.update(range(xs[0], xs[1] + 1))
    points: list[Point] = []
    for x in sorted(candidates):
        for z in _all_nth_roots(dup_eval(G, x, ZZ), m):
            points.append((x, z))
    return points


def superelliptic(f: ExprLike, x: Symbol, m: int) -> list[Point]:
    """All the integer solutions ``(x, z)`` of ``z**m = f(x)``, for a
    polynomial ``f`` with integer coefficients, by Runge's method (some
    ``m1 >= 2`` divides ``m`` and ``deg f`` and the leading coefficient
    of ``f`` is an ``m1``-th power) or, for an even ``m``, because ``f``
    is negative for large ``|x|``. ``NotImplementedError`` when neither
    applies, ``ValueError`` when ``f`` is an ``m``-th power (infinitely
    many solutions).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_curves import superelliptic
    >>> x = symbols('x')
    >>> superelliptic(x**4 + x + 1, x, 2)
    [(-1, -1), (-1, 1), (0, -1), (0, 1)]
    >>> superelliptic(x**3 + x + 1, x, 3)
    [(-1, -1), (0, 1)]
    """
    poly = Poly(f, x)
    coefficients: list[int] = []
    for c in poly.all_coeffs():
        if not isinstance(c, Integer):
            raise TypeError('a polynomial with integer coefficients is expected, not %s' % (f,))
        coefficients.append(c.p)
    G = dup_strip(coefficients, ZZ)
    if len(G) > 1 and (len(G) - 1) % m == 0:
        b = _nth_root(G[0], m)
        if b is not None and not _power_part(G, m, b)[1]:
            raise ValueError('%s is the %d-th power of a polynomial' % (f, m))
    points = _power_points(G, m)
    if points is None:
        raise NotImplementedError("Runge's condition does not hold for z**%d = %s" % (m, f))
    return points


# ---------------------------------------------------------------------------
# the curves

#: a family of integer points: rational polynomials ``(v(n), W(n))`` in an integer ``n`` (dense, highest first)
PolynomialFamily = tuple[list[Fraction], list[Fraction]]


def _square_split(g: Sequence[int]) -> tuple[list[int], list[int]]:
    """``(h, k)`` with ``g = h**2*k``, ``k`` squarefree (up to its content,
    which is squarefree too) and ``h`` with a positive leading
    coefficient, for a nonzero integer polynomial ``g``."""
    content, factors = dup_zz_factor(dup_strip(list(g), ZZ), ZZ)
    s = _square_part(content)
    h: list[int] = [s]
    k: list[int] = [content//(s*s)]
    for f, e in factors:
        if e//2:
            h = dup_mul(h, dup_pow(f, e//2, ZZ), ZZ)
        if e % 2:
            k = dup_mul(k, f, ZZ)
    return h, k


def _on_family(v0: int, w0: int, families: Sequence[PolynomialFamily]) -> bool:
    """Whether ``(v0, w0) = (v(n), W(n))`` for an integer ``n`` and one of
    the families."""
    for v, w in families:
        difference = dup_strip(dup_sub(v, [Fraction(v0)], QQ), QQ)
        if not difference:
            continue
        common = lcm(*(c.denominator for c in difference))
        for n in _integer_roots([int(c*common) for c in difference]):
            if dup_eval(w, Fraction(n), QQ) == w0:
                return True
    return False


def _root_points(g: Sequence[int]) -> Optional[tuple[list[Point], list[PolynomialFamily]]]:
    """The integer solutions ``(v, W)`` of ``W**2 = g(v)`` for a nonzero
    integer polynomial ``g``: finitely many points and polynomial families
    ``(v(n), W(n))``, together all of them, every point in one family or
    listed once; ``None`` when no method applies.

    With ``g = h**2*k`` (:func:`_square_split`), a solution with ``h(v)
    != 0`` has ``k(v) = (W/h(v))**2``, the square of a rational number
    which is an integer, hence ``W = z*h(v)`` with ``z**2 = k(v)``; the
    others are the integer roots of ``h`` with ``W = 0``. ``z**2 = k(v)``:
    for a constant ``k = r**2`` the families ``(n, +-r*h(n))``; for ``k =
    k1*v + k0`` the family ``v = (n**2 - k0)/k1``, ``z = n``; for a
    quadratic ``k`` the solver of binary quadratic equations, when it
    finds finitely many solutions (``None`` for Pell's families); for a
    cubic Mordell's equation (:func:`_cubic_points`) and for degree four
    and more Runge's method (:func:`_power_points`)."""
    G = dup_strip(list(g), ZZ)
    if not G:
        return None
    h, k = _square_split(G)
    degree = len(k) - 1
    points: list[Point] = []
    families: list[PolynomialFamily] = []
    hq = [Fraction(c) for c in h]
    if degree == 0:
        r = _nth_root(k[0], 2)
        if r is not None:
            for sign in sorted({r, -r}):
                families.append(([Fraction(1), Fraction(0)], [sign*c for c in hq]))
    elif degree == 1:
        k1, k0 = k
        v_n = [Fraction(1, k1), Fraction(0), Fraction(-k0, k1)]
        families.append((v_n, dup_mul([Fraction(1), Fraction(0)], dup_compose(hq, v_n, QQ), QQ)))
    else:
        found: Optional[list[Point]]
        if degree == 2:
            found = _conic_points(k)
        elif degree == 3:
            cubic = _cubic_points(k)
            found = None if isinstance(cubic, _Cusp) else cubic
            if found is None:
                # the quartic Thue equations may take long: a time limit, after which the route gives up
                found = within_time_limit(lambda: _two_torsion_points(k), settings.timeout, native=True)
        else:
            found = _power_points(k, 2)
        if found is None:
            return None
        points.extend((v, z*dup_eval(h, v, ZZ)) for v, z in found)
    if len(h) > 1:
        points.extend((v, 0) for v in _integer_roots(h))
    kept = sorted({p for p in points if not _on_family(p[0], p[1], families)})
    return kept, families


#: the moduli of the local test of ``w**2 = P(s)``
_LOCAL_MODULI: Final = (3, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23, 25, 27, 29, 31, 32, 37, 41, 43, 47, 49, 64)


def _locally_insoluble(P: Sequence[int]) -> bool:
    """Whether ``w**2 = P(s)`` has no solution modulo one of
    :data:`_LOCAL_MODULI` (then none in integers)."""
    for m in _LOCAL_MODULI:
        squares = {w*w % m for w in range(m)}
        if not any(dup_eval(list(P), s, ZZ) % m in squares for s in range(m)):
            return True
    return False


def _form_locally_insoluble(form: Sequence[int]) -> bool:
    """Whether ``F(u, v) = 1`` has no solution modulo one of
    :data:`_LOCAL_MODULI` (then none in integers)."""
    n = len(form) - 1
    for m in _LOCAL_MODULI:
        if not any(sum(c*pow(u, n - i, m)*pow(v, i, m) for i, c in enumerate(form)) % m == 1 % m
                   for u in range(m) for v in range(m)):
            return True
    return False


def _form_points_one(form: Sequence[int]) -> Optional[list[Point]]:
    """All ``(u, v)`` with ``F(u, v) = 1`` for a binary form of degree ``n
    >= 3`` (the coefficients of ``X**n, X**(n-1)*Y, ..., Y**n``); ``None``
    when the solvers do not conclude.

    A form with a content other than 1 has no such point; a linear factor
    ``L`` takes the value ``+-1``, a line whose points are the integer
    roots of a polynomial; an irreducible form goes to the Thue solver
    after a change of variables of ``SL_2(Z)`` which makes the leading
    coefficient the smallest value ``F(u, v)`` found (as
    :func:`_thue_one`: the order ``Z[a0*theta]`` of the solver then has
    smaller units); the other forms go to the binary form solver of
    :mod:`~sympy_extras.solvers.diophantine`."""
    F = list(form)
    n = len(F) - 1
    if _content(F) != 1 or _form_locally_insoluble(F):
        return []
    stripped = dup_strip(F, ZZ)
    factors = dup_zz_factor(stripped, ZZ)[1] if len(stripped) > 1 else []
    linear = [f for f, _ in factors if len(f) == 2]
    if F[0] == 0 or linear:
        alpha, beta = (linear[0][0], linear[0][1]) if F[0] != 0 else (0, 1)
        s, r, _ = igcdex(alpha, beta)
        points: list[Point] = []
        for e in (1, -1):
            u0, v0 = e*s, e*r
            values = dup_sub(_form_on_line(F, u0, beta, v0, -alpha), [1], ZZ)
            if not dup_strip(values, ZZ):
                return None
            for t in _integer_roots(values):
                points.append((u0 + beta*t, v0 - alpha*t))
        return points
    if len(factors) == 1 and factors[0][1] == 1 and len(factors[0][0]) == n + 1:
        candidates: list[tuple[int, int, int]] = []
        for u in range(0, 21):
            for v in range(-20, 21):
                if gcd(u, v) == 1 and (u > 0 or v == 1):
                    value = abs(sum(c*u**(n - i)*v**i for i, c in enumerate(F)))
                    if value:
                        candidates.append((value, u, v))
        candidates.sort()
        for _, u, v in candidates[:4]:
            s, minus_q, _ = igcdex(u, v)
            q = -minus_q
            G = _form_on_line(F, q, u, s, v)
            G = [0]*(n + 1 - len(G)) + G
            try:
                solutions = ThueEquation(G, 1).solve()
            except NotImplementedError:
                continue
            return [(u*X + q*Y, v*X + s*Y) for X, Y in solutions]
        return None
    m_, n_ = Symbol('m', integer=True), Symbol('n', integer=True)
    G_expr = add(*[mul(Integer(c), power(m_, Integer(n - i)), power(n_, Integer(i))) for i, c in enumerate(F) if c],
                 Integer(-1))
    try:
        found = _solve(DiophantineEquation(G_expr, [m_, n_]), Symbol('t', integer=True))
    except NotImplementedError:
        return None
    result: list[Point] = []
    for a, b in found:
        if not isinstance(a, Integer) or not isinstance(b, Integer):
            return None
        result.append((a.p, b.p))
    return result


def _reduced_binary_quadratic(a: int, b: int, c: int) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    """An equivalent form ``(a', b', c')`` of ``a*p**2 + b*p*q + c*q**2``
    with ``|b'| <= |a'| <= |c'|`` (or ``a' = 0``) and the matrix ``(m11,
    m12, m21, m22)`` of ``SL_2(Z)`` with ``(p, q) = (m11*p' + m12*q',
    m21*p' + m22*q')``: Gauss's steps, the translation ``p -> p - k*q``
    which puts ``b`` in ``(-|a|, |a|]`` and the exchange ``(p, q) -> (-q,
    p)`` while ``|c| < |a|`` (``|a|`` decreases at every exchange)."""
    m11, m12, m21, m22 = 1, 0, 0, 1
    while a != 0:
        # p = p' - k*q': a, b - 2*k*a, c - k*b + k**2*a
        k = (b + abs(a))//(2*abs(a)) if a > 0 else -((b + abs(a))//(2*abs(a)))
        if b - 2*k*a <= -abs(a):
            k -= 1 if a > 0 else -1
        a, b, c = a, b - 2*k*a, c - k*b + k*k*a
        m12, m22 = m12 - k*m11, m22 - k*m21
        if abs(c) >= abs(a):
            break
        # p = -q', q = p': c, -b, a
        a, b, c = c, -b, a
        m11, m12, m21, m22 = m12, -m11, m22, -m21
    return (a, b, c), (m11, m12, m21, m22)


def _even_quartic_points(A: int, B: int, C: int) -> Optional[list[Point]]:
    """All the integer solutions ``(s, w)`` of ``w**2 = A*s**4 + B*s**2 +
    C`` for ``A > 0`` not a square and ``C != 0``, by quartic Thue
    equations; ``None`` when a step does not conclude.

    With ``X = 2*A*s**2 + B`` and ``Y = 2*w``: ``X**2 - A*Y**2 = N =
    B**2 - 4*A*C``. Every solution of this norm equation is ``(X1 +
    Y1*sqrt(A))*(p + q*sqrt(A))**2`` with ``(X1, Y1)`` a fundamental
    solution (:func:`~sympy_extras.ntheory.quadratic_forms.pell_fundamental_solutions`),
    its negative, or one of them times the least unit ``eps`` of norm 1,
    and ``p**2 - A*q**2 = 1`` (the even and the odd powers of ``eps``).
    Comparing the rational parts, ``X - B = 2*A*s**2`` reads ``(X1 -
    B)*p**2 + 2*A*Y1*p*q + A*(X1 + B)*q**2 = 2*A*s**2`` (``B`` written
    ``B*(p**2 - A*q**2)``), a ternary quadratic form in ``(p, q, s)``
    whose integer zeros are the families ``k*(F1, F2, F3)(m, n)``
    (:func:`~sympy_extras.solvers.conics.cone_families`); ``p**2 - A*q**2
    = 1`` gives ``k = +-1`` and the quartic Thue equation ``F1**2 -
    A*F2**2 = 1`` in ``(m, n)`` (:func:`_form_points_one`)."""
    from sympy_extras.ntheory.quadratic_forms import pell_fundamental_solutions
    from sympy_extras.solvers.conics import cone_families
    N = B*B - 4*A*C
    if N == 0 or C == 0:
        return None
    units = pell_fundamental_solutions(A, 1)
    if not units:
        return None
    e1, e2 = units[0]
    candidates: set[int] = set()
    solved: dict[tuple[int, ...], Optional[list[Point]]] = {}
    for X0, Y0 in pell_fundamental_solutions(A, N):
        for sign in (1, -1):
            for odd in (False, True):
                X1, Y1 = sign*X0, sign*Y0
                if odd:
                    X1, Y1 = X1*e1 + A*Y1*e2, X1*e2 + Y1*e1
                # the binary part reduced by (p, q) = M (p', q'), M of SL_2(Z), keeps the coefficients small
                (a, b, c), (m11, m12, m21, m22) = _reduced_binary_quadratic(X1 - B, 2*A*Y1, A*(X1 + B))
                content = _content([a, b, c, 2*A])
                families = cone_families((a//content, c//content, -2*A//content, b//content, 0, 0))
                if families is None:
                    return None
                for E1, E2, F3 in families:
                    F1 = [m11*u + m12*v for u, v in zip(E1, E2)]
                    F2 = [m21*u + m22*v for u, v in zip(E1, E2)]
                    q1, q2 = dup_strip(F1, ZZ), dup_strip(F2, ZZ)
                    G = dup_sub(dup_mul(q1, q1, ZZ), dup_mul_ground(dup_mul(q2, q2, ZZ), A, ZZ), ZZ)
                    G = [0]*(5 - len(G)) + dup_strip(G, ZZ)
                    key = tuple(G)
                    if key not in solved:
                        solved[key] = _form_points_one(G)
                    solutions = solved[key]
                    if solutions is None:
                        return None
                    for a, b in solutions:
                        value = F3[0]*a*a + F3[1]*a*b + F3[2]*b*b
                        candidates.update((value, -value))
    points: list[Point] = []
    for v in sorted(candidates):
        for w in _all_nth_roots(A*v**4 + B*v*v + C, 2):
            points.append((v, w))
    return points


def _two_torsion_points(k: Sequence[int]) -> Optional[list[Point]]:
    """All ``(v, W)`` with ``W**2 = k(v)`` for a squarefree cubic ``k``
    with a rational root ``r/q`` (a rational point of order 2), by the
    descent over the rationals; ``None`` when it does not conclude.

    ``k = L*k2`` with ``L = q*v - r`` and ``k2`` quadratic with integer
    coefficients. A prime dividing ``L(v)`` and ``k2(v)`` divides the
    integer ``R = q**2*k2(r/q)`` (``q*v = r`` modulo it), so that for ``L !=
    0`` the squarefree part ``delta`` of ``L`` divides ``R`` (with a sign),
    ``L = delta*s**2`` and ``k2(v) = delta*w**2`` (``W = delta*s*w``).
    With ``v = (delta*s**2 + r)/q`` and ``w' = q*w``: ``w'**2 = P(s) =
    k2_2*delta*s**4 + (2*k2_2*r + k2_1*q)*s**2 + R/delta``, a quartic
    whose integer points are finite and found by Runge's method when its
    leading coefficient is a square, by the sign when it is negative
    (:func:`_power_points`), or are none when it has no solution modulo
    a small number (:func:`_locally_insoluble`). Every rational root is
    tried until one concludes for all ``delta``."""
    k = dup_strip(list(k), ZZ)
    for root in _rational_roots([Fraction(c) for c in k]):
        r, q = root.numerator, root.denominator
        k2, remainder = dup_div(k, [q, -r], ZZ)
        if remainder or len(k2) != 3:
            continue
        a2, a1, a0 = k2
        R = a2*r*r + a1*r*q + a0*q*q
        if R == 0:
            # the root is double: k is not squarefree
            return None
        points: set[Point] = set()
        if r % q == 0:
            points.add((r//q, 0))
        complete = True
        radical = [p for p in factorint(abs(R)) if p > 1]
        for subset in range(1 << len(radical)):
            d = 1
            for i, p in enumerate(radical):
                if subset >> i & 1:
                    d *= p
            for delta in (d, -d):
                P = [a2*delta, 0, 2*a2*r + a1*q, 0, R//delta]
                found: Optional[list[Point]]
                if a2*delta > 0 and _nth_root(a2*delta, 2) is None:
                    if _locally_insoluble(P):
                        continue
                    found = _even_quartic_points(a2*delta, 2*a2*r + a1*q, R//delta)
                else:
                    found = _power_points(P, 2)
                if found is None:
                    complete = False
                    break
                for s_, w_ in found:
                    numerator = delta*s_*s_ + r
                    if numerator % q or (delta*s_*w_) % q:
                        continue
                    points.add((numerator//q, delta*s_*w_//q))
            if not complete:
                break
        if complete:
            return sorted(points)
    return None


def _conic_points(k: Sequence[int]) -> Optional[list[Point]]:
    """The integer solutions ``(v, z)`` of ``z**2 = k(v)`` for a quadratic
    ``k``, by the solver of binary quadratic equations; ``None`` when they
    are infinitely many (Pell's families) or not found."""
    v, z = Symbol('v', integer=True), Symbol('z', integer=True)
    k2, k1, k0 = k
    equation = DiophantineEquation(add(mul(Integer(k2), power(v, Integer(2))), mul(Integer(k1), v), Integer(k0),
                                       mul(Integer(-1), power(z, Integer(2)))), [v, z])
    try:
        solutions = _solve(equation, Symbol('t', integer=True))
    except NotImplementedError:
        return None
    points: list[Point] = []
    for a, b in solutions:
        if not isinstance(a, Integer) or not isinstance(b, Integer):
            return None
        points.append((a.p, b.p))
    return points


def _quadratic_route(terms: Terms, t: Symbol) -> Optional[set[tuple[Expr, Expr]]]:
    """``alpha(v)*u**2 + beta(v)*u + gamma(v) = 0`` (``u`` the second
    unknown): ``W**2 = g(v)`` for ``W = 2*alpha(v)*u + beta(v)`` and ``g =
    beta**2 - 4*alpha*gamma`` (:func:`_root_points`), ``u = (W -
    beta(v))/(2*alpha(v))`` where it is an integer; at the integer roots
    of a polynomial ``alpha`` the equation is linear in ``u``. The
    families of ``W**2 = g(v)`` are kept for a constant ``alpha`` only
    (for another one the problem is ``None``)."""
    if max(j for _, j in terms) != 2:
        return None
    alpha = _column(terms, 2)
    if alpha[0] < 0:
        terms = {key: -c for key, c in terms.items()}
        alpha = _column(terms, 2)
    beta = _column(terms, 1)
    gamma = _column(terms, 0)
    g = dup_strip(dup_sub(dup_mul(beta, beta, ZZ), dup_mul_ground(dup_mul(alpha, gamma, ZZ), 4, ZZ), ZZ), ZZ)
    if not g:
        # W = 0: u = -beta(v)/(2*alpha(v)), a rational function; the curve is a double line
        return None
    found = _root_points(g)
    if found is None:
        return None
    points, families = found
    result: set[tuple[Expr, Expr]] = set()
    if families:
        if len(alpha) > 1:
            return None
        a = alpha[0]
        beta_q = [Fraction(c) for c in beta]
        for v_n, w_n in families:
            u_n = dup_strip([c/(2*a) for c in dup_sub(w_n, dup_compose(beta_q, v_n, QQ), QQ)], QQ)
            expressions = _families([v_n, u_n], t)
            if expressions is None:
                return None
            result.update((f[0], f[1]) for f in expressions)
    for v, W in points:
        denominator = 2*dup_eval(alpha, v, ZZ)
        if denominator == 0:
            continue
        numerator = W - dup_eval(beta, v, ZZ)
        if numerator % denominator == 0:
            result.add((Integer(v), Integer(numerator//denominator)))
    if len(alpha) > 1:
        for v in _integer_roots(alpha):
            b, c = dup_eval(beta, v, ZZ), dup_eval(gamma, v, ZZ)
            if b == 0:
                if c == 0:
                    # the line v = const is a component
                    return None
                continue
            if c % b == 0:
                result.add((Integer(v), Integer(-c//b)))
    return result


def _linear_route(terms: Terms, t: Symbol) -> Optional[set[tuple[Expr, Expr]]]:
    """``alpha(v)*u + beta(v) = 0`` (``u`` the second unknown): for a
    constant ``alpha`` the families ``(n, -beta(n)/alpha)`` at the ``n``
    where the value is an integer; otherwise ``alpha(v)`` divides
    ``beta(v)``, hence the resultant ``N`` of ``alpha`` and ``beta`` (an
    integer combination ``S*alpha + T*beta``), so that ``v`` is an integer
    root of one of the ``alpha - d`` for the divisors ``d`` of ``N``
    (``None`` when ``N = 0``: a common factor, a line component)."""
    if max(j for _, j in terms) != 1:
        return None
    alpha = _column(terms, 1)
    beta = _column(terms, 0)
    if len(alpha) == 1:
        a = alpha[0]
        expressions = _families([[Fraction(1), Fraction(0)], dup_strip([Fraction(-c, a) for c in beta], QQ)], t)
        if expressions is None:
            return None
        return {(f[0], f[1]) for f in expressions}
    N = dup_resultant(alpha, beta, ZZ) if beta else 0
    if N == 0 or abs(N) > 10**60:
        return None
    result: set[tuple[Expr, Expr]] = set()
    for d in divisors(abs(N)):
        for value in (d, -d):
            for v in _integer_roots(dup_sub(alpha, [value], ZZ)):
                b = dup_eval(beta, v, ZZ)
                if b % value == 0:
                    result.add((Integer(v), Integer(-b//value)))
    return result


def _separated_route(terms: Terms) -> Optional[set[tuple[Expr, Expr]]]:
    """``A(u) + B(v) = 0`` with ``A(u) = c*(u + e)**m + A(-e)``, ``m >=
    3``: ``Z**m = F(v)`` for ``Z = c*(q*u + r)``, ``e = r/q``."""
    if any(i and j for i, j in terms):
        return None
    m = max(j for _, j in terms)
    if m < 3 or max(i for i, _ in terms) < 1:
        return None
    c = terms[(0, m)]
    e = Fraction(terms.get((0, m - 1), 0), m*c)
    for j in range(1, m - 1):
        if Fraction(terms.get((0, j), 0)) != c*comb(m, j)*e**(m - j):
            return None
    r, q = e.numerator, e.denominator
    B = _column(terms, 0)
    # c*(q*u + r)**m = q**m*(-B(v)) + c*r**m
    G = dup_add(dup_mul_ground(B, -q**m, ZZ), [c*r**m], ZZ)
    F = dup_mul_ground(G, c**(m - 1), ZZ)
    points = _power_points(F, m)
    if points is None:
        return None
    result: set[tuple[Expr, Expr]] = set()
    for v, Z in points:
        if Z % c == 0 and (Z//c - r) % q == 0:
            result.add((Integer(v), Integer((Z//c - r)//q)))
    return result


def _bounded_route(terms: Terms, x: Symbol, y: Symbol) -> Optional[set[tuple[Expr, Expr]]]:
    """The curves whose form of highest degree has no real zero: their
    real points are bounded."""
    d = max(i + j for i, j in terms)
    top = [terms.get((d - k, k), 0) for k in range(d + 1)]
    if d < 3 or top[0] == 0 or top[-1] == 0:
        return None
    if dup_isolate_real_roots([Fraction(c) for c in top]):
        return None
    expr = add(*[mul(Integer(c), power(x, i), power(y, j)) for (i, j), c in terms.items()])
    discriminant = Poly(Poly(expr, y).discriminant(), x)
    coefficients: list[int] = []
    for c in discriminant.all_coeffs():
        if not isinstance(c, Integer):
            return None
        coefficients.append(c.p)
    if not dup_strip(coefficients, ZZ):
        return None
    xs = _real_root_range(coefficients)
    result: set[tuple[Expr, Expr]] = set()
    if xs is None:
        # as many real points over every x as over a large one: none
        return result
    _check_size(xs[0], xs[1], 'the projection of the bounded curve')
    for v in range(xs[0], xs[1] + 1):
        column = [sum(c*v**i for (i, j), c in terms.items() if j == k) for k in range(d, -1, -1)]
        for w in _integer_roots(column):
            result.add((Integer(v), Integer(w)))
    return result


def _top_lines(top: Sequence[int]) -> Optional[list[tuple[int, int]]]:
    """The linear factors ``alpha*x + beta*y`` over the rationals of the
    form ``sum(top[k]*x**(d - k)*y**k)``, when they are simple and its
    other irreducible factors have no real zero; ``None`` otherwise."""
    d = len(top) - 1
    stripped = dup_strip(list(top), ZZ)
    # F(t, 1) loses a degree for each factor y
    multiplicity = d - (len(stripped) - 1)
    if multiplicity > 1:
        return None
    lines: list[tuple[int, int]] = [(0, 1)] if multiplicity else []
    _, factors = dup_zz_factor(stripped, ZZ)
    for f, e in factors:
        if len(f) == 2:
            if e > 1:
                return None
            lines.append((f[0], f[1]))
        elif dup_isolate_real_roots([Fraction(c) for c in f]):
            return None
    return lines


def _side_margin(f: list[Fraction], lines: Sequence[list[Fraction]]) -> Optional[Fraction]:
    """A rational ``eps > 0`` with ``sum((f/l)**2 for l in lines) > eps`` on
    ``[-1, 1]`` (exactly, by Sturm sequences); ``None`` when the sum
    vanishes there."""
    h: list[Fraction] = []
    for line in lines:
        quotient, remainder = dup_div(f, line, QQ)
        if remainder:
            return None
        h = dup_add(h, dup_mul(quotient, quotient, QQ), QQ)
    h = dup_strip(h, QQ)
    one = Fraction(1)
    if not h or dup_count_real_roots(h, -one, one) or dup_eval(h, -one, QQ) <= 0:
        return None
    eps = min(dup_eval(h, Fraction(v), QQ) for v in (-1, 0, 1))/2
    while dup_count_real_roots(dup_sub(h, [eps], QQ), -one, one):
        eps /= 4
    return eps


def _points_on_line(terms: Terms, alpha: int, beta: int, j: int) -> Optional[list[Point]]:
    """The integer points of ``P = 0`` on ``alpha*x + beta*y = j``
    (``alpha``, ``beta`` coprime); ``None`` when the line is a component."""
    s, r, _ = igcdex(alpha, beta)
    x0, y0 = j*s, j*r
    # (x, y) = (x0 + beta*t, y0 - alpha*t)
    X = dup_strip([beta, x0], ZZ)
    Y = dup_strip([-alpha, y0], ZZ)
    values: list[int] = []
    for (i, k), c in terms.items():
        values = dup_add(values, dup_mul_ground(dup_mul(dup_pow(X, i, ZZ), dup_pow(Y, k, ZZ), ZZ), c, ZZ), ZZ)
    if not dup_strip(values, ZZ):
        return None
    return [(x0 + beta*t, y0 - alpha*t) for t in _integer_roots(values)]


def _lines_route(terms: Terms) -> Optional[set[tuple[Expr, Expr]]]:
    """Runge's method when the real zeros of the form ``P_d`` of highest
    degree are rational and simple: the integer points lie on finitely
    many lines ``L = j`` for the linear factors ``L`` of ``P_d``."""
    d = max(i + j for i, j in terms)
    top = [terms.get((d - k, k), 0) for k in range(d + 1)]
    lines = _top_lines(top)
    if not lines:
        return None
    # |P_d(w)| >= c*min|L(w)| on max(|w_1|, |w_2|) = 1, with c**2 = eps/len(lines): on the sides x = 1 and y = 1
    # (the others by symmetry) P_d = L*G_L and max |G_L| >= c
    on_x = _side_margin([Fraction(c) for c in reversed(top)],
                        [dup_strip([Fraction(beta), Fraction(alpha)], QQ) for alpha, beta in lines])
    on_y = _side_margin([Fraction(c) for c in top],
                        [dup_strip([Fraction(alpha), Fraction(beta)], QQ) for alpha, beta in lines])
    if on_x is None or on_y is None:
        return None
    eps = min(on_x, on_y)
    # on the curve, with r = max(|x|, |y|) >= 1: c*r**(d - 1)*min|L(x, y)| <= |P_d(x, y)| = |P_<d(x, y)| <= S*r**(d - 1)
    S = sum(abs(c) for (i, j), c in terms.items() if i + j < d)
    J = isqrt(floor(S*S*len(lines)/eps))
    _check_size(-J*len(lines), J*len(lines), 'the lines of Runge\'s method')
    result: set[tuple[Expr, Expr]] = set()
    for alpha, beta in lines:
        for j in range(-J, J + 1):
            points = _points_on_line(terms, alpha, beta, j)
            if points is None:
                return None
            result.update((Integer(u), Integer(v)) for u, v in points)
    return result


def _shift_terms(terms: Terms, a: Fraction, b: Fraction) -> RationalTerms:
    """``P(X + a, Y + b)``."""
    shifted: RationalTerms = {}
    for (i, j), c in terms.items():
        for k in range(i + 1):
            for l in range(j + 1):
                key = (k, l)
                shifted[key] = shifted.get(key, Fraction(0)) + c*comb(i, k)*comb(j, l)*a**(i - k)*b**(j - l)
    return {key: c for key, c in shifted.items() if c}


def _multiply_terms(f: RationalTerms, g: RationalTerms) -> RationalTerms:
    product: RationalTerms = {}
    for (i, j), c in f.items():
        for (k, l), e in g.items():
            key = (i + k, j + l)
            product[key] = product.get(key, Fraction(0)) + c*e
    return {key: c for key, c in product.items() if c}


def _shift_of(terms: Terms, d: int) -> Optional[tuple[Fraction, Fraction]]:
    """``(a, b)`` with ``P_{d-1} = -(a*dF/dx + b*dF/dy)`` for the form
    ``F = P_d`` of highest degree; ``None`` when there is none or it is
    not unique."""
    gx = [Fraction((d - k)*terms.get((d - k, k), 0)) for k in range(d)]
    gy = [Fraction((k + 1)*terms.get((d - 1 - k, k + 1), 0)) for k in range(d)]
    rhs = [Fraction(-terms.get((d - 1 - k, k), 0)) for k in range(d)]
    for k in range(d):
        for l in range(k + 1, d):
            det = gx[k]*gy[l] - gx[l]*gy[k]
            if det:
                a = (rhs[k]*gy[l] - rhs[l]*gy[k])/det
                b = (gx[k]*rhs[l] - gx[l]*rhs[k])/det
                if all(a*gx[i] + b*gy[i] == rhs[i] for i in range(d)):
                    return a, b
                return None
    return None


def _shifted_form_route(terms: Terms, x: Symbol, y: Symbol, t: Symbol) -> Optional[set[tuple[Expr, Expr]]]:
    """``P(x, y) = g(F(x - a, y - b))`` for a binary form ``F``."""
    d = max(i + j for i, j in terms)
    if d < 3:
        return None
    shift = _shift_of(terms, d)
    if shift is None:
        return None
    a, b = shift
    shifted = _shift_terms(terms, a, b)
    degrees = sorted({i + j for i, j in shifted if i + j})
    d0 = degrees[0]
    if any(s % d0 for s in degrees):
        return None
    F = {key: c for key, c in shifted.items() if sum(key) == d0}
    # g(t) = sum(lambda_s*t**(s/d0)): Q_s = lambda_s*F**(s/d0)
    g = [Fraction(0)]*(degrees[-1]//d0 + 1)
    g[-1] = shifted.get((0, 0), Fraction(0))
    power_of_F: RationalTerms = {(0, 0): Fraction(1)}
    for exponent in range(1, degrees[-1]//d0 + 1):
        power_of_F = _multiply_terms(power_of_F, F)
        Q = {key: c for key, c in shifted.items() if sum(key) == exponent*d0}
        main = min(power_of_F)
        ratio = Q.get(main, Fraction(0))/power_of_F[main]
        if set(Q) - set(power_of_F) or any(Q.get(key, Fraction(0)) != ratio*c for key, c in power_of_F.items()):
            return None
        g[len(g) - 1 - exponent] = ratio
    roots = _rational_roots(g)
    if not roots:
        return set()
    if d0 < 3:
        # a quadratic or linear form: left to the factorisation and the quadratic solvers
        return None
    q = lcm(a.denominator, b.denominator)
    a1, b1 = int(a*q), int(b*q)
    den = lcm(*(c.denominator for c in F.values()))
    form = add(*[mul(Integer(int(c*den)), power(x, i), power(y, j)) for (i, j), c in F.items()])
    result: set[tuple[Expr, Expr]] = set()
    for root in roots:
        # F(U/q, V/q) = root for U = q*x - a1, V = q*y - b1
        value = root*den*q**d0
        if value.denominator != 1:
            continue
        equation = DiophantineEquation(add(form, Integer(-value.numerator)), [x, y])
        for U, V in _solve(equation, t):
            if isinstance(U, Integer) and isinstance(V, Integer):
                if (U.p + a1) % q == 0 and (V.p + b1) % q == 0:
                    result.add((Integer((U.p + a1)//q), Integer((V.p + b1)//q)))
            elif q == 1:
                result.add((add(U, Integer(a1)), add(V, Integer(b1))))
            else:
                return None
    return result


def _solve_terms(terms: Terms, x: Symbol, y: Symbol, t: Symbol) -> Optional[set[tuple[Expr, Expr]]]:
    """The integer solutions of ``P(x, y) = 0`` by the first method which
    applies; ``None`` when none does."""
    found = _shifted_form_route(terms, x, y, t)
    if found is not None:
        return found
    found = _bounded_route(terms, x, y)
    if found is not None:
        return found
    found = _lines_route(terms)
    if found is not None:
        return found
    for swap in (False, True):
        oriented = _swapped(terms) if swap else terms
        result = _linear_route(oriented, t)
        if result is None:
            result = _quadratic_route(oriented, t)
        if result is None:
            result = _separated_route(oriented)
        if result is not None:
            return {(b, a) for a, b in result} if swap else result
    return None


def solve_curve(equation: DiophantineEquation, param: Optional[Symbol] = None) -> set[Solution]:
    """The integer solutions of an equation in two unknowns analysed by
    :class:`~sympy_extras.solvers.diophantine.DiophantineEquation`, in the
    order of its unknowns (the entry point of
    :func:`~sympy_extras.solvers.diophantine.diophantine`).
    ``NotImplementedError`` when no method of this module applies.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import DiophantineEquation
    >>> from sympy_extras.solvers.diophantine_curves import solve_curve
    >>> x, y = symbols('x y')
    >>> sorted(solve_curve(DiophantineEquation(y**2 - x**3 + 2)))
    [(3, -5), (3, 5)]
    """
    if equation.dimension != 2:
        raise ValueError('an equation in two unknowns is expected')
    x, y = equation.symbols
    t = _parameter(param.name if param is not None else 't', equation.symbols)
    content = _content(list(equation.coefficients.values()))
    terms: Terms = {(m[0], m[1]): c//content for m, c in equation.coefficients.items()}
    found = _solve_terms(terms, x, y, t)
    if found is None:
        raise NotImplementedError('No method of diophantine_curves applies to %s = 0 (an equation of positive genus '
                                  'which is neither of Mordell\'s type nor of Runge\'s).' % (equation.equation,))
    for u, v in found:
        if isinstance(u, Integer) and isinstance(v, Integer):
            wrong = _evaluate(terms, u.p, v.p) != 0
        else:
            wrong = expand(to_expr(equation.equation.subs({x: u, y: v}))) != 0
        if wrong:
            raise RuntimeError('(%s, %s) is no solution of %s = 0' % (u, v, equation.equation))
    return {(u, v) for u, v in found}


def diop_curve(eq: ExprLike, syms: Optional[Sequence[Symbol]] = None, param: Optional[Symbol] = None
               ) -> set[Solution]:
    """The integer solutions of the polynomial equation ``eq = 0`` in two
    unknowns (sorted, or ``syms``) by the methods of this module:
    Mordell's equation and the cubics which reduce to it, Runge's method,
    bounded curves and shifted binary forms. ``NotImplementedError`` when
    none applies.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_curves import diop_curve
    >>> x, y = symbols('x y')
    >>> sorted(diop_curve(y**2 - x**3 - 1))
    [(-1, 0), (0, -1), (0, 1), (2, -3), (2, 3)]
    >>> diop_curve(y**2 - x**3)
    {(t**2, t**3)}
    >>> sorted(diop_curve((x + 1)**3 - 2*(y - 2)**3 - 1))
    [(-2, 1), (0, 2)]
    """
    return solve_curve(DiophantineEquation(eq, syms), param)
