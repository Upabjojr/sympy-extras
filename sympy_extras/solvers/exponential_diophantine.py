r"""Exponential Diophantine equations: Pillai's equation $a^x - b^y = c$,
the integer zeros of exponential polynomials, sums of powers
($S$-unit equations such as $a^x + b^y = c^z$) and equations of
Ramanujan–Nagell type $X^2 + D = K c^n$.

**Pillai's equation.** For integers $a, b \ge 2$ and $c \ne 0$,
:func:`pillai` returns *all* the pairs of non-negative integers with
$a^x - b^y = c$; there are finitely many (Pillai 1931 for coprime bases,
by Siegel's theorem; effectively by Baker's method), and the list is
proved complete:

1. If $a$ and $b$ are multiplicatively dependent, $a = g^i$ and
   $b = g^j$, the equation is $g^u - g^v = c$: the smaller power divides
   $c$ and the quotient of the powers minus one is at most $|c|$.
2. Otherwise, for a solution with $x, y \ge 1$ and $b^y \ge 2 |c|$, the
   linear form $\Lambda = x \log a - y \log b = \log(1 + c/b^y)$ is not
   zero and $|\Lambda| \le 2 |c| / b^y$. The theorem of Baker and
   Wüstholz, $\log |\Lambda| > -C \max(\log \max(x, y), 1)$ with $C = 18
   \cdot 3! \cdot 2^3 \cdot 32^4 \log 4 \cdot h'(a)\, h'(b)$ and $h'(a) =
   \max(\log a, 1)$, gives a bound $y < Y_0$ (about $10^{11}$).
3. The bound is reduced with the continued fraction of $\theta = \log b
   / \log a$: since $|\theta - x/y| \le 2|c| / (y\, b^y \log a)$, either
   $b^y \le 4 |c| y / \log a$, or $x/y$ is a convergent $p_k/q_k$ of
   $\theta$ (Legendre) with $q_k \le y < Y_0$, and then $|\theta -
   p_k/q_k| > 1/((a_{k+1} + 2) q_k^2)$ gives $b^y < 2 |c| (A + 2) Y_0 /
   \log a$, $A$ the largest partial quotient met before the denominators
   pass $Y_0$. Both bound $y$ by a few dozen.
4. The remaining values of $y$ are tried: $b^y + c$ must be a power of
   $a$ (exact integer arithmetic).

With coefficients, $r a^x - s b^y = c$ (``pillai(a, b, c, r, s)``), the
linear form has a third logarithm $\log(r/s)$ with coefficient one: the
Baker–Wüstholz bound for three logarithms is reduced by the lemma of
Baker and Davenport in the form of Dujella and Pethő (a convergent
$p/q$ of $\theta = \log a/\log b$ for which $q \log(r/s)/\log b$ is far
from an integer).

**Exponential polynomials.** :func:`exponential_polynomial_roots` finds
all the integers $n$ with $\sum_i p_i(n)\, a_i^n = 0$ for polynomials
$p_i$ with rational coefficients and distinct positive rational bases
$a_i$ (``2**n = n**2``, ``3**n + 4**n = 5**n``): beyond an explicit $N$
the term of the largest base dominates the sum of the others wherever
its polynomial does not vanish (for $n \to -\infty$, that of the
smallest base); the integers below are tried, and beyond $N$ the zeros
are the common zeros of that polynomial and of the sum of the other
terms, found recursively.

Examples
========

>>> from sympy_extras.solvers.exponential_diophantine import pillai, exponential_polynomial_roots
>>> pillai(3, 2, 1)                 # 3**x - 2**y = 1: Catalan's 9 - 8 = 1
[(1, 1), (2, 3)]
>>> pillai(2, 3, 13)                # 16 - 3 = 256 - 243 = 13
[(4, 1), (8, 5)]
>>> pillai(2, 5, 3)                 # 4 - 1 = 8 - 5 = 128 - 125 = 3
[(2, 0), (3, 1), (7, 3)]
>>> pillai(5, 7, 1)
[]
>>> from fractions import Fraction
>>> one, zero = [Fraction(1)], [Fraction(0)]
>>> exponential_polynomial_roots([([Fraction(1)], Fraction(2)), ([Fraction(-1), Fraction(0), Fraction(0)], Fraction(1))])
[2, 4]
>>> exponential_polynomial_roots([(one, Fraction(3)), (one, Fraction(4)), ([Fraction(-1)], Fraction(5))])
[2]

The first of these is ``2**n = n**2``, the second ``3**n + 4**n =
5**n``.

**Sums of powers.** :func:`power_sum_solutions` finds all the integer
exponent vectors $m$ (in given ranges) with $\sum_i c_i \prod_j
b_{ij}^{m_j} = 0$, rational $c_i$ and $b_{ij}$: ``3**x + 4**y = 5**z``,
``2**x + 3**y = 5**z``, ``3**x - 2**y = 1``. Two terms are a linear
system for the exponents. The directions along which all the terms scale
alike (the kernel of the exponent map) give families, as ``2**x + 2**y =
2**z`` along $(1, 1, 1)$; what is left has finitely many solutions
(Mahler [8]_ for three terms). They are found by:

1. the valuations at the primes dividing a base of every term: two of
   the smallest valuations are equal, a linear equation in the
   exponents, which fixes an exponent or ties two of them;
2. Pillai's equation and exponential polynomials in one unknown, above;
3. otherwise the sieve of Bertók and Hajdu [7]_: the exponents above
   thresholds $T$ are excluded by congruences modulo $p^e$, $p$ dividing
   a base, $p^e$ dividing the terms above $T$, and modulo auxiliary
   primes $q$ whose $q - 1$ divides the period of the residues of the
   exponents; the exponents below $T$ are fixed one by one and the rest
   solved recursively. When no congruence excludes the large exponents
   (as happens when there is a solution with all of them large) a
   ``NotImplementedError`` is raised, never an incomplete answer.

**Two cancelling pairs.** ``c1 a**x + c2 a**z + c3 b**y + c4 b**w = 0``
with coprime bases and pairs which cancel (``-c2/c1`` a power of ``a``,
``-c4/c3`` one of ``b``; ``2**x + 3**y = 2**z + 3**w``) has the family on
which both pairs vanish, with all the exponents large, so that no
congruence bounds them. After shifting ``z`` and ``w`` it is ``C (a**x -
a**z) = D (b**w - b**y)``; :func:`cancelling_pair_solutions` finds the
other solutions, ``C a**z (a**u - 1) = D b**y (b**v - 1)`` with ``u, v >=
1``: the valuations at the primes of ``a`` and ``b`` (lifting the
exponent) make ``z`` and ``y`` logarithmic in ``v`` and ``u``, so that
``C a**X - D b**Y`` is at most polynomial in the exponents, and Baker's
method with continued fractions bounds them, as for Pillai's equation
with a constant which grows slowly.

**Ramanujan–Nagell.** :func:`ramanujan_nagell` finds all $X, n \ge 0$
with $X^2 + D = K c^n$: with $n = 2m + s$ it is $X^2 - K c^s U^2 = -D$,
$U = c^m$, a Pell equation whose solutions are finitely many classes of
binary recurrences (Nagell's bounds [9]_ for their fundamental
solutions); a term of a recurrence is a power of $c$ only below a bound
by Baker–Wüstholz for three logarithms, reduced by Dujella–Pethő [6]_,
or by continued fractions when the three logarithms are dependent.

References
==========

.. [1] A. Baker, G. Wüstholz, *Logarithmic forms and group varieties*,
       Journal für die reine und angewandte Mathematik 442 (1993), 19-62.
.. [2] S. S. Pillai, *On the inequality 0 < a^x - b^y <= n*, Journal of
       the Indian Mathematical Society 19 (1931), 1-11.
.. [3] R. J. Stroeker, R. Tijdeman, *Diophantine equations*, in
       Computational Methods in Number Theory, MC Tract 155, 1982,
       321-369.
.. [4] B. M. M. de Weger, *Algorithms for Diophantine equations*, CWI
       Tract 65, 1989, Chapters 3 and 4.
.. [5] N. P. Smart, *The Algorithmic Resolution of Diophantine
       Equations*, Cambridge University Press, 1998, Chapters V and VI.
.. [6] A. Dujella, A. Pethő, *A generalization of a theorem of Baker
       and Davenport*, Quarterly Journal of Mathematics 49 (1998),
       291-306.
.. [7] Cs. Bertók, L. Hajdu, *A Hasse-type principle for exponential
       Diophantine equations and its applications*, Mathematics of
       Computation 85 (2016), 849-860.
.. [8] K. Mahler, *Zur Approximation algebraischer Zahlen. I. Über den
       größten Primteiler binärer Formen*, Mathematische Annalen 107
       (1933), 691-730.
.. [9] T. Nagell, *Introduction to Number Theory*, Wiley 1951, Theorems
       108 and 108a.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import ceil, floor, gcd, isqrt
from typing import Final, Optional, Sequence

import mpmath

from sympy_extras.core._precision import working_digits

from sympy_extras.ntheory import divisors, factorint, primerange
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.rootisolation import dup_isolate_real_roots_sqf
from sympy_extras.polys.sqfreetools import dup_sqf_part
from sympy_extras.solvers.diophantine import _diop_DN
from sympy_extras.solvers.integers import hermite_normal_form_with_transform

#: how many convergents beyond the first large enough one are tried in
#: the reduction with three logarithms
_CONVERGENTS = 60

__all__ = ['pillai', 'exponential_polynomial_roots', 'power_sum_solutions', 'cancelling_pair_solutions',
           'ramanujan_nagell', 'ExponentialTerm', 'RationalPowerTerm', 'Bounds', 'Exponents', 'ExponentFamily',
           'PairSolution']

#: a term ``p(n) * base**n``: the coefficients of ``p`` (highest degree
#: first) and the positive rational base
ExponentialTerm = tuple[list[Fraction], Fraction]


# ---------------------------------------------------------------------------
# Pillai's equation

def _exponent_of(value: int, base: int) -> Optional[int]:
    """``x >= 0`` with ``base**x == value``, or ``None``."""
    if value < 1:
        return None
    x = 0
    while value % base == 0:
        value //= base
        x += 1
    return x if value == 1 else None


def _common_base(a: int, b: int) -> Optional[tuple[int, int, int]]:
    """``(g, i, j)`` with ``a = g**i`` and ``b = g**j`` when ``a`` and
    ``b`` are multiplicatively dependent, ``None`` otherwise."""
    fa, fb = factorint(a), factorint(b)
    if set(fa) != set(fb):
        return None
    ea = 0
    for e in fa.values():
        ea = gcd(ea, e)
    eb = 0
    for e in fb.values():
        eb = gcd(eb, e)
    # a = ra**ea and b = rb**eb with ra, rb not perfect powers: dependent
    # exactly when ra == rb
    if any(fa[p]*eb != fb[p]*ea for p in fa):
        return None
    g = 1
    for p, e in fa.items():
        g *= p**(e//ea)
    return g, ea, eb


def _dependent_solutions(g: int, i: int, j: int, c: int) -> list[tuple[int, int]]:
    """The solutions of ``g**(i x) - g**(j y) = c``."""
    solutions: list[tuple[int, int]] = []
    size = abs(c)
    v = 0
    while g**v <= size:
        w = 1
        while g**w - 1 <= size:
            if g**v*(g**w - 1) == size:
                # the larger exponent is v + w
                u, low = (v + w, v) if c > 0 else (v, v + w)
                if u % i == 0 and low % j == 0:
                    solutions.append((u//i, low//j))
            w += 1
        v += 1
    return solutions


def _baker_bound(a: int, b: int, c: int) -> int:
    """``Y0`` such that no solution with ``x, y >= 1`` and ``b**y >= 2
    |c|`` has ``y >= Y0`` (Baker–Wüstholz for two logarithms)."""
    with working_digits(50):
        log_a, log_b = mpmath.log(a), mpmath.log(b)
        constant = (18*6*8*32**4*mpmath.log(4)*max(log_a, mpmath.mpf(1))*max(log_b, mpmath.mpf(1)))
        kappa = max(mpmath.mpf(1), (log_b + 1)/log_a)
        offset = mpmath.log(2*abs(c))
        # y log b - log(2 |c|) < C max(log(kappa y), 1): the largest
        # solution of the equality, by iteration from above
        y = mpmath.mpf(10)**40
        for _ in range(200):
            y = (constant*max(mpmath.log(kappa*y), mpmath.mpf(1)) + offset)/log_b
        bound = int(mpmath.ceil(y*mpmath.mpf('1.001'))) + 2
        # beyond the bound the left-hand side grows faster
        if not (bound > constant/log_b and bound*log_b - offset > constant*max(mpmath.log(kappa*bound), 1)):
            raise ArithmeticError('the Baker bound was not established')
        return bound


def _partial_quotients(a: int, b: int, limit: int, digits: int) -> list[int]:
    """The partial quotients ``a_0, ..., a_k`` of ``log b/log a``, ``k``
    the first index with a denominator ``q_k >= limit``: with them, every
    ``a_(j + 1)`` for the convergents with ``q_j < limit``."""
    with working_digits(digits):
        theta = mpmath.log(b)/mpmath.log(a)
        quotients: list[int] = []
        q_previous, q = 1, 0
        while True:
            term = int(mpmath.floor(theta))
            quotients.append(term)
            q_previous, q = q, term*q + q_previous
            if q >= limit:
                return quotients
            fraction = theta - term
            if fraction == 0:
                raise ArithmeticError('the continued fraction ended')
            theta = 1/fraction


#: the digits at which the partial quotients are given up (they start at
#: three times the digits of the bound, plus 60)
_MAX_QUOTIENT_DIGITS = 1 << 16


def _settled_quotients(a: int, b: int, limit: int) -> list[int]:
    """:func:`_partial_quotients` with digits enough for them: the same
    at twice the digits. ``ArithmeticError`` when they are not settled
    at :data:`_MAX_QUOTIENT_DIGITS` digits (the loop had no end: each
    round doubles the digits and the cost of the logarithms with them)."""
    digits = 3*len(str(limit)) + 60
    quotients = _partial_quotients(a, b, limit, digits)
    while quotients != _partial_quotients(a, b, limit, 2*digits):
        # not enough digits for these partial quotients
        digits *= 2
        if digits > max(_MAX_QUOTIENT_DIGITS, 8*(3*len(str(limit)) + 60)):
            raise ArithmeticError('the partial quotients of log(%d)/log(%d) are not settled at %d digits'
                                  % (b, a, digits))
        quotients = _partial_quotients(a, b, limit, digits)
    return quotients


def _reduced_bound(a: int, b: int, c: int, bound: int) -> int:
    """A bound on ``y`` for the solutions with ``x, y >= 1`` and ``b**y
    >= 2 |c|``, from the continued fraction of ``log b/log a``."""
    quotients = _settled_quotients(a, b, bound)
    largest = max(quotients[1:])
    with working_digits(50):
        log_a, log_b = mpmath.log(a), mpmath.log(b)
        # x/y a convergent: b**y < 2 |c| (A + 2) Y0/log a
        y = int(mpmath.ceil(mpmath.log(2*abs(c)*(largest + 2)*bound/log_a)/log_b)) + 1
    # x/y no convergent: b**y <= 4 |c| y/log a, false from some y on;
    # with log a > 1/2 it is enough that b**y > 8 |c| y
    small = 1
    while b**small <= 8*abs(c)*small:
        small += 1
    return max(y, small)


def _dependence(a: int, b: int, r: int, s: int) -> Optional[tuple[int, int, int]]:
    """``(k, i, j)`` with ``k > 0`` and ``(r/s)**k = a**i b**j`` when
    ``r/s`` is multiplicatively dependent on the independent ``a`` and
    ``b``, ``None`` otherwise."""
    fa, fb = factorint(a), factorint(b)
    exponents: dict[int, int] = {}
    for prime, e in factorint(r).items():
        exponents[prime] = exponents.get(prime, 0) + e
    for prime, e in factorint(s).items():
        exponents[prime] = exponents.get(prime, 0) - e
    primes = sorted(set(fa) | set(fb))
    if any(e and prime not in primes for prime, e in exponents.items()):
        return None
    for p1 in primes:
        for p2 in primes:
            determinant = fa.get(p1, 0)*fb.get(p2, 0) - fa.get(p2, 0)*fb.get(p1, 0)
            if determinant == 0:
                continue
            e1, e2 = exponents.get(p1, 0), exponents.get(p2, 0)
            u = Fraction(e1*fb.get(p2, 0) - e2*fb.get(p1, 0), determinant)
            v = Fraction(fa.get(p1, 0)*e2 - fa.get(p2, 0)*e1, determinant)
            if any(u*fa.get(prime, 0) + v*fb.get(prime, 0) != exponents.get(prime, 0) for prime in primes):
                return None
            k = u.denominator*v.denominator//gcd(u.denominator, v.denominator)
            return k, int(u*k), int(v*k)
    return None


def _three_logarithms_baker(a: int, b: int, c: int, r: int, s: int) -> tuple[int, int]:
    """``(Y0, M)``: no solution of ``r a**x - s b**y = c`` with ``y >=
    1`` and ``s b**y >= 2 |c|`` has ``y >= Y0``, and those below have
    ``x <= M`` (Baker–Wüstholz for the three logarithms of ``a``, ``b``
    and ``r/s``)."""
    with working_digits(50):
        log_a, log_b = mpmath.log(a), mpmath.log(b)
        log_ratio = abs(mpmath.log(mpmath.mpf(r)/s))
        constant = (18*24*81*32**5*mpmath.log(6)*max(log_a, mpmath.mpf(1))*max(log_b, mpmath.mpf(1))
                    * max(mpmath.log(max(r, s)), mpmath.mpf(1)))
        kappa = max(mpmath.mpf(1), (log_b + log_ratio + 1)/log_a)
        offset = mpmath.log(2*abs(c)) - mpmath.log(s)
        y = mpmath.mpf(10)**60
        for _ in range(300):
            y = (constant*max(mpmath.log(kappa*y), mpmath.mpf(1)) + offset)/log_b
        bound = int(mpmath.ceil(y*mpmath.mpf('1.001'))) + 2
        if not (bound > constant/log_b and bound*log_b - offset > constant*max(mpmath.log(kappa*bound), 1)):
            raise ArithmeticError('the Baker bound was not established')
        return bound, int(mpmath.ceil(kappa*bound)) + 1


def _dependent_coefficient_bound(a: int, b: int, c: int, s: int, k: int, j: int, bound: int) -> int:
    """A bound on ``y`` when ``(r/s)**k = a**i b**j``: then ``k Lambda =
    X log a - Y log b`` with ``X = k x + i`` and ``Y = k y - j``, and
    ``|log b/log a - X/Y| <= 2 k |c|/(s b**y Y log a)`` for ``Y > 0``.
    Either ``s b**y log a <= 4 k |c| Y``, or ``X/Y`` is a convergent with
    ``Y < k Y0 + |j|`` and ``s b**y < 2 k |c| (A + 2) Y/log a``."""
    largest = k*bound + abs(j) + 1
    quotients = _settled_quotients(a, b, largest)
    top = max(quotients[1:])
    with working_digits(50):
        y = int(mpmath.ceil(mpmath.log(2*k*abs(c)*(top + 2)*largest/(s*mpmath.log(a)))/mpmath.log(b))) + 1
    small = 1
    while s*b**small <= 8*k*abs(c)*(k*small + abs(j)):
        small += 1
    return max(y, small, abs(j) + 1)


def _three_logarithms_bound(a: int, b: int, c: int, r: int, s: int) -> int:
    """A bound on ``y`` for the solutions of ``r a**x - s b**y = c``
    with ``y >= 1`` and ``s b**y >= 2 |c|``, ``r != s`` coprime.

    ``Lambda = x log a - y log b + log(r/s) = log(1 + c/(s b**y))`` is a
    non-zero linear form in three logarithms with ``|Lambda| <= 2 |c|/(s
    b**y)``; Baker–Wüstholz bounds ``y`` and then ``x <= M``. Dividing by
    ``log b``: ``|x theta - y + mu| <= A b**-y`` with ``theta = log a/log
    b``, ``mu = log(r/s)/log b``, ``A = 2 |c|/(s log b)``. For a
    convergent ``p/q`` of ``theta``, ``q (x theta - y + mu) = x (q theta
    - p) + (x p - y q) + q mu`` is at least ``eps = ||q mu|| - M ||q
    theta||`` in absolute value (``||.||`` the distance to the nearest
    integer), so that ``eps > 0`` gives ``b**y < A q/eps`` (the lemma of
    Baker and Davenport in the form of Dujella and Pethő). When ``r/s``
    is multiplicatively dependent on ``a`` and ``b`` the form has two
    logarithms and continued fractions do
    (:func:`_dependent_coefficient_bound`)."""
    bound, largest_x = _three_logarithms_baker(a, b, c, r, s)
    dependence = _dependence(a, b, r, s)
    if dependence is not None:
        return _dependent_coefficient_bound(a, b, c, s, dependence[0], dependence[2], bound)
    digits = 2*len(str(largest_x)) + 260
    with working_digits(digits):
        log_b = mpmath.log(b)
        theta = mpmath.log(a)/log_b
        mu = mpmath.log(mpmath.mpf(r)/s)/log_b
        weight = 2*abs(c)/(s*log_b)
        rest = theta
        q_previous, q = 1, 0
        tried = 0
        while tried < _CONVERGENTS:
            term = int(mpmath.floor(rest))
            q_previous, q = q, term*q + q_previous
            fraction = rest - term
            if fraction == 0:
                break
            rest = 1/fraction
            if q <= 6*largest_x:
                continue
            tried += 1
            if len(str(q)) > digits//2 - 40:
                break
            eps = abs(q*mu - mpmath.nint(q*mu)) - largest_x*abs(q*theta - mpmath.nint(q*theta))
            if eps > mpmath.mpf(10)**-30:
                return int(mpmath.floor(mpmath.log(weight*q/eps)/log_b)) + 2
    raise ArithmeticError('the reduction with the convergents of log %d/log %d fails for %d/%d' % (a, b, r, s))


def pillai(a: int, b: int, c: int, r: int = 1, s: int = 1) -> list[tuple[int, int]]:
    """All the pairs of integers ``x, y >= 0`` with ``r*a**x - s*b**y ==
    c``, for integers ``a, b >= 2``, ``r, s >= 1`` and ``c != 0``,
    sorted.

    The list is complete: the exponents are bounded by the theorem of
    Baker and Wüstholz on linear forms in logarithms, the bound is
    reduced (by continued fractions for ``r = s``, by the lemma of Baker
    and Davenport otherwise), and the rest is searched.

    Examples
    ========

    >>> from sympy_extras.solvers.exponential_diophantine import pillai
    >>> pillai(2, 3, -1)
    [(1, 1), (3, 2)]
    >>> pillai(2, 3, 5)
    [(3, 1), (5, 3)]
    >>> pillai(3, 2, -5)
    [(1, 3), (3, 5)]
    >>> pillai(4, 2, 12)                  # dependent bases: 16 - 4
    [(2, 2)]
    >>> pillai(10, 3, 73)                 # 100 - 27
    [(2, 3)]

    With coefficients, ``5**x - 2*2**y = -3`` (``125 - 128``) and
    ``5*5**x - 11**y = 4`` (``125 - 121``):

    >>> pillai(5, 2, -3, s=2)
    [(0, 1), (1, 2), (3, 6)]
    >>> pillai(5, 11, 4, r=5)
    [(0, 0), (2, 2)]
    """
    if a < 2 or b < 2:
        raise ValueError('the bases must be at least 2')
    if r < 1 or s < 1:
        raise ValueError('the coefficients must be positive')
    if c == 0:
        raise ValueError('c must not be zero (a**x = b**y has (0, 0) and, for dependent bases, infinitely many '
                         'solutions)')
    common_factor = gcd(r, s)
    if c % common_factor:
        return []
    r, s, c = r//common_factor, s//common_factor, c//common_factor
    solutions: set[tuple[int, int]] = set()
    common = _common_base(a, b)
    if common is not None and r == 1 and s == 1:
        return sorted(set(_dependent_solutions(common[0], common[1], common[2], c)))
    if common is not None:
        # a = g**i, b = g**j: the smaller of g**(i x), g**(j y) divides c
        x, power = 0, 1
        while power <= abs(c):
            quotient, remainder = divmod(r*power - c, s)
            y_found = _exponent_of(quotient, b) if remainder == 0 else None
            if y_found is not None:
                solutions.add((x, y_found))
            x, power = x + 1, power*a
        y, power = 0, 1
        while power <= abs(c):
            quotient, remainder = divmod(c + s*power, r)
            x_found = _exponent_of(quotient, a) if remainder == 0 else None
            if x_found is not None:
                solutions.add((x_found, y))
            y, power = y + 1, power*b
        return sorted(solutions)
    if r == 1 and s == 1:
        limit = _reduced_bound(a, b, c, _baker_bound(a, b, c))
    else:
        limit = _three_logarithms_bound(a, b, c, r, s)
    # the y with s b**y < 2 |c| are not covered by the bounds
    while s*b**limit < 2*abs(c):
        limit += 1
    power = 1
    for y in range(limit + 1):
        quotient, remainder = divmod(c + s*power, r)
        x_found = _exponent_of(quotient, a) if remainder == 0 else None
        if x_found is not None:
            solutions.add((x_found, y))
        power *= b
    return sorted(solutions)


# ---------------------------------------------------------------------------
# exponential polynomials

def _evaluate(p: list[Fraction], n: int) -> Fraction:
    value = Fraction(0)
    for coefficient in p:
        value = value*n + coefficient
    return value


def _merged(terms: Sequence[ExponentialTerm]) -> list[ExponentialTerm]:
    """The terms with equal bases added, the zero terms dropped, sorted
    by decreasing base."""
    by_base: dict[Fraction, list[Fraction]] = {}
    for p, base in terms:
        base = Fraction(base)
        if base <= 0:
            raise ValueError('the bases must be positive')
        current = by_base.get(base, [])
        size = max(len(current), len(p))
        total = [Fraction(0)]*size
        for k, coefficient in enumerate(reversed(current)):
            total[size - 1 - k] += coefficient
        for k, coefficient in enumerate(reversed(p)):
            total[size - 1 - k] += Fraction(coefficient)
        while total and total[0] == 0:
            total.pop(0)
        by_base[base] = total
    return sorted(((p, base) for base, p in by_base.items() if p), key=lambda term: -term[1])


def _integer_roots(p: list[Fraction]) -> list[int]:
    """The integer roots of a non-zero polynomial: its real roots are
    isolated in intervals shorter than one, whose integers are tried."""
    if len(p) <= 1:
        return []
    found: set[int] = set()
    for low, high in dup_isolate_real_roots_sqf(dup_sqf_part(p, QQ), Fraction(1, 2)):
        for candidate in range(floor(low), ceil(high) + 1):
            if _evaluate(p, candidate) == 0:
                found.add(candidate)
    return sorted(found)


def _dominance_bound(terms: list[ExponentialTerm]) -> int:
    """``N >= 1`` such that for every integer ``n >= N`` which is not a
    root of the polynomial of the first term (the largest base), that
    term is larger in absolute value than the sum of the others.

    At such an ``n`` the polynomial is at least ``1/D`` in absolute
    value, ``D`` a common denominator of its coefficients, and the other
    polynomials are at most ``||p||_1 n**E``, ``E`` their largest
    degree: it is enough that ``ratio**n > D S n**E``, ``ratio`` the
    quotient of the two largest bases, which holds from some ``n`` on
    because the left-hand side grows faster beyond ``E/log(ratio)``."""
    lead, base = terms[0]
    denominator = 1
    for c in lead:
        denominator = denominator*c.denominator//gcd(denominator, c.denominator)
    ratio = base/terms[1][1]
    excess = max(len(q) - 1 for q, _ in terms[1:])
    weight = denominator*sum((sum((abs(c) for c in q), Fraction(0)) for q, _ in terms[1:]), Fraction(0))
    # log(ratio) >= 1 - 1/ratio
    n = max(int(excess/(1 - 1/ratio)) + 1, 1)
    while ratio**n <= weight*Fraction(n)**excess:
        n *= 2
    return n


def _nonnegative_zeros(terms: list[ExponentialTerm]) -> list[int]:
    """The integers ``n >= 0`` at which the sum of the terms (merged,
    by decreasing base, not empty) vanishes."""
    lead = terms[0][0]
    if len(terms) == 1:
        return [n for n in _integer_roots(lead) if n >= 0]
    bound = _dominance_bound(terms)
    zeros: list[int] = []
    powers = [Fraction(1)]*len(terms)
    for n in range(bound):
        if sum((_evaluate(q, n)*power for (q, _), power in zip(terms, powers)), Fraction(0)) == 0:
            zeros.append(n)
        powers = [power*base for power, (_, base) in zip(powers, terms)]
    # beyond the bound the sum can vanish only where the first
    # polynomial does, and there it is the sum of the other terms
    for n in _nonnegative_zeros(terms[1:]):
        if n >= bound and _evaluate(lead, n) == 0:
            zeros.append(n)
    return zeros


def exponential_polynomial_roots(terms: Sequence[ExponentialTerm]) -> list[int]:
    """All the integers ``n`` (of either sign) with ``sum p_i(n)
    a_i**n == 0``.

    Parameters
    ==========

    terms : pairs ``(p, a)``: the coefficients of the polynomial ``p``
        (rational, highest degree first) and the positive rational base
        ``a``. Terms with the same base are added.

    Raises ``ValueError`` when the sum is identically zero.

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.solvers.exponential_diophantine import exponential_polynomial_roots
    >>> F = Fraction
    >>> exponential_polynomial_roots([([F(1)], F(2)), ([F(-1), F(-1)], F(1))])           # 2**n = n + 1
    [0, 1]
    >>> exponential_polynomial_roots([([F(1)], F(2)), ([F(1)], F(1, 2)), ([F(-5, 2)], F(1))])   # 2**n + 2**-n = 5/2
    [-1, 1]
    >>> exponential_polynomial_roots([([F(1)], F(2)), ([F(1)], F(3))])                    # 2**n + 3**n = 0
    []
    """
    merged = _merged(terms)
    if not merged:
        raise ValueError('the sum is identically zero')
    zeros = set(_nonnegative_zeros(merged))
    # n -> -n: the bases inverted, the polynomials reflected
    mirrored = _merged([([c*(-1)**(len(p) - 1 - k) for k, c in enumerate(p)], 1/base) for p, base in merged])
    zeros.update(-n for n in _nonnegative_zeros(mirrored))
    return sorted(zeros)


# ---------------------------------------------------------------------------
# sums of powers in several exponents: S-unit equations

#: a term ``c * prod_k bases[k]**m_k`` of a sum of powers: an integer
#: coefficient and one positive integer base for each unknown exponent
#: (1 where the term does not depend on it)
PowerTerm = tuple[int, tuple[int, ...]]
#: a term with a rational coefficient and positive rational bases
RationalPowerTerm = tuple[Fraction, tuple[Fraction, ...]]
#: a value of every unknown exponent
Exponents = tuple[int, ...]
#: the least and the greatest value of an unknown, ``None`` for no bound
Bounds = tuple[Optional[int], Optional[int]]

#: the auxiliary primes of the sieve are below this
_SIEVE_PRIME_LIMIT = 4000
#: the moduli of the sieve are below this
_SIEVE_MODULUS_LIMIT = 10**9
#: the factors by which the common period of the exponents grows
_SIEVE_SCHEDULE = (2, 2, 3, 2, 5, 3, 2, 7, 2, 3, 5, 11, 13, 2, 3, 7, 17, 19, 2, 5, 23)
#: the most residue vectors the sieve keeps
_SIEVE_CANDIDATES = 60000
#: the most values tried by the sieve at one step (candidates times lifts)
_SIEVE_WORK = 3000000


def _valuation(n: int, p: int) -> int:
    """The exponent of the prime ``p`` in the nonzero integer ``n``."""
    n = abs(n)
    v = 0
    while n % p == 0:
        n //= p
        v += 1
    return v


def _carmichael_factors(p: int, e: int) -> dict[int, int]:
    """The factorisation of Carmichael's function of ``p**e``: the
    exponent of the group of units modulo ``p**e``."""
    if p == 2:
        return {} if e == 1 else ({2: 1} if e == 2 else {2: e - 2})
    factors = dict(factorint(p - 1))
    if e > 1:
        factors[p] = factors.get(p, 0) + e - 1
    return factors


@lru_cache(maxsize=65536)
def _order_of(a: int, p: int, e: int) -> int:
    """The multiplicative order of ``a`` modulo ``p**e`` (``p`` does
    not divide ``a``)."""
    return _order_modulo(a, p**e, _carmichael_factors(p, e))


@lru_cache(maxsize=1)
def _auxiliary_primes() -> tuple[int, ...]:
    """The primes below :data:`_SIEVE_PRIME_LIMIT` whose ``p - 1``
    divides the largest period of the sieve (only for them is every
    order of a base sure to divide it)."""
    largest = 1
    for factor in _SIEVE_SCHEDULE:
        largest *= factor
    return tuple(p for p in primerange(2, _SIEVE_PRIME_LIMIT) if largest % (p - 1) == 0)


def _order_modulo(a: int, modulus: int, exponent_factors: dict[int, int]) -> int:
    """The multiplicative order of ``a`` (coprime to ``modulus``), given
    the factorisation of a multiple of it."""
    order = 1
    for q, e in exponent_factors.items():
        order *= q**e
    for q in exponent_factors:
        while order % q == 0 and pow(a, order//q, modulus) == 1:
            order //= q
    return order


def _merge_power_terms(terms: Sequence[PowerTerm]) -> list[PowerTerm]:
    """The terms with the same bases added and the zero ones dropped, in a
    fixed order."""
    total: dict[tuple[int, ...], int] = {}
    for c, bases in terms:
        total[bases] = total.get(bases, 0) + c
    return sorted(((c, bases) for bases, c in total.items() if c), key=lambda term: (term[1], term[0]))


def _fix_exponent(terms: Sequence[PowerTerm], k: int, value: int) -> list[PowerTerm]:
    """The terms with the ``k``-th unknown replaced by ``value >= 0``."""
    return [(c*bases[k]**value, bases[:k] + bases[k + 1:]) for c, bases in terms]


def _insert(solution: Exponents, k: int, value: int) -> Exponents:
    return solution[:k] + (value,) + solution[k:]


def _integer_linear_solution(A: list[list[int]], b: list[int]) -> Optional[tuple[list[int], list[list[int]]]]:
    """A particular integer solution of ``A m = b`` and a basis of the
    integer solutions of ``A m = 0`` (by the Hermite normal form), or
    ``None`` when there is no integer solution."""
    n = len(A[0]) if A else 0
    H, U = hermite_normal_form_with_transform(A)
    y: list[Optional[int]] = [None]*n
    for i in range(len(A)):
        pivot = next((j for j in range(n) if H[i][j] != 0 and all(H[r][j] == 0 for r in range(i))), None)
        residual = b[i]
        for j in range(n):
            value = y[j]
            if value is not None:
                residual -= H[i][j]*value
        if pivot is None:
            if residual != 0:
                return None
            continue
        if residual % H[i][pivot] != 0:
            return None
        y[pivot] = residual//H[i][pivot]
    fixed = [0 if v is None else v for v in y]
    particular = [sum(U[i][j]*fixed[j] for j in range(n)) for i in range(n)]
    kernel = [[U[i][j] for i in range(n)] for j in range(n) if y[j] is None]
    return particular, kernel


def _primes_of(values: Sequence[int]) -> list[int]:
    primes: set[int] = set()
    for v in values:
        if v not in (0, 1, -1):
            primes.update(factorint(abs(v)))
    return sorted(primes)


def _two_power_terms(terms: Sequence[PowerTerm], d: int) -> set[Exponents]:
    """The solutions ``m >= 0`` of ``c1 P1(m) + c2 P2(m) = 0``: the prime
    exponents of ``P1/P2 = -c2/c1`` are a linear system. ``NotImplementedError``
    when the solutions are infinitely many."""
    (c1, b1), (c2, b2) = terms
    if (c1 > 0) == (c2 > 0):
        return set()
    ratio = Fraction(-c2, c1)
    primes = _primes_of(list(b1) + list(b2) + [ratio.numerator, ratio.denominator])
    A = [[_valuation(b1[k], p) - _valuation(b2[k], p) for k in range(d)] for p in primes]
    rhs = [_valuation(ratio.numerator, p) - _valuation(ratio.denominator, p) for p in primes]
    if not primes:
        return {tuple(0 for _ in range(d))} if d == 0 else set()
    found = _integer_linear_solution(A, rhs)
    if found is None:
        return set()
    particular, kernel = found
    if not kernel:
        return {tuple(particular)} if all(v >= 0 for v in particular) else set()
    if len(kernel) > 1:
        raise NotImplementedError('a product of powers with more than one free direction')
    direction = kernel[0]
    # particular + t*direction >= 0
    low: Optional[int] = None
    high: Optional[int] = None
    for p, v in zip(particular, direction):
        if v > 0:
            bound = -(p//v)
            low = bound if low is None else max(low, bound)
        elif v < 0:
            bound = p//(-v)
            high = bound if high is None else min(high, bound)
        elif p < 0:
            return set()
    if low is not None and high is not None:
        return {tuple(p + t*v for p, v in zip(particular, direction)) for t in range(low, high + 1)}
    raise NotImplementedError('infinitely many solutions')


def _same_sign_pair(c0: int, c1: int, b1: int, c2: int, b2: int) -> list[tuple[int, int]]:
    """The ``x, y >= 0`` with ``c1 b1**x + c2 b2**y = c0`` when ``c1``
    and ``c2`` have the same sign: both terms are below ``|c0|``."""
    if c1 < 0:
        c0, c1, c2 = -c0, -c1, -c2
    found: list[tuple[int, int]] = []
    x, power = 0, c1
    while power < c0:
        rest = c0 - power
        if rest % c2 == 0:
            y = _exponent_of(rest//c2, b2)
            if y is not None:
                found.append((x, y))
        x, power = x + 1, power*b1
    return found


def _pillai_shape(terms: Sequence[PowerTerm], d: int) -> Optional[set[Exponents]]:
    """The solutions of ``c0 + c1 a**x + c2 b**y = 0`` (two unknowns,
    each in one term) by :func:`pillai`; ``None`` for other shapes."""
    if d != 2 or len(terms) != 3:
        return None
    constants = [c for c, bases in terms if all(b == 1 for b in bases)]
    powers = [(c, bases) for c, bases in terms if any(b != 1 for b in bases)]
    if len(constants) != 1 or len(powers) != 2:
        return None
    (c1, bases1), (c2, bases2) = powers
    k1 = [k for k in range(d) if bases1[k] != 1]
    k2 = [k for k in range(d) if bases2[k] != 1]
    if len(k1) != 1 or len(k2) != 1 or k1[0] == k2[0]:
        return None
    i, j = k1[0], k2[0]
    a, b, c0 = bases1[i], bases2[j], constants[0]
    pairs: list[tuple[int, int]]
    if (c1 > 0) == (c2 > 0):
        pairs = _same_sign_pair(-c0, c1, a, c2, b)
    else:
        try:
            if c1 > 0:
                pairs = pillai(a, b, -c0, c1, -c2)
            else:
                pairs = [(x, y) for y, x in pillai(b, a, -c0, c2, -c1)]
        except ArithmeticError as error:
            raise NotImplementedError(str(error))
    solutions: set[Exponents] = set()
    for x, y in pairs:
        m = [0, 0]
        m[i], m[j] = x, y
        solutions.add((m[0], m[1]))
    return solutions


def _power_sum(terms: Sequence[PowerTerm], m: Sequence[int]) -> int:
    total = 0
    for c, bases in terms:
        value = c
        for b, e in zip(bases, m):
            value *= b**e
        total += value
    return total


class _Modulus:
    """A modulus ``p**e`` of the sieve: the terms which do not vanish
    modulo it, and the orders of their bases (the tables of the powers are
    built when the modulus is first used)."""

    def __init__(self, terms: Sequence[PowerTerm], p: int, e: int, d: int) -> None:
        modulus = p**e
        self.modulus: Final[int] = modulus
        period = 1
        active: list[tuple[int, list[tuple[int, int, int]]]] = []
        for c, bases in terms:
            if any(b % p == 0 for b in bases):
                continue
            orders: list[tuple[int, int, int]] = []
            for k in range(d):
                if bases[k] == 1:
                    continue
                order = _order_of(bases[k] % modulus, p, e)
                period = period*order//gcd(period, order)
                orders.append((k, bases[k], order))
            active.append((c % modulus, orders))
        #: the least common multiple of the orders of the bases
        self.period: Final[int] = period
        self._active: Final[list[tuple[int, list[tuple[int, int, int]]]]] = active
        self._tables: list[tuple[int, list[tuple[int, list[int]]]]] = []

    def _build(self) -> None:
        for c, orders in self._active:
            tables: list[tuple[int, list[int]]] = []
            for k, base, order in orders:
                power, table = 1, []
                for _ in range(order):
                    table.append(power)
                    power = power*base % self.modulus
                tables.append((k, table))
            self._tables.append((c, tables))

    def allows(self, residues: Sequence[int]) -> bool:
        """Whether the sum can vanish modulo ``p**e`` for exponents with
        these residues modulo a multiple of :attr:`period`."""
        if not self._tables and self._active:
            self._build()
        total = 0
        for c, tables in self._tables:
            value = c
            for k, table in tables:
                value = value*table[residues[k] % len(table)]
            total += value
        return total % self.modulus == 0


#: the largest period of a modulus of the sieve
_SIEVE_PERIOD_LIMIT = 100000


def _sieve_moduli(terms: Sequence[PowerTerm], d: int, thresholds: Sequence[int]) -> list[list[_Modulus]]:
    """For each prime the moduli ``p**e`` (increasing ``e``) at which the
    terms with a base divisible by ``p`` vanish for all the exponents
    ``m_k >= thresholds[k]``, with a period below
    :data:`_SIEVE_PERIOD_LIMIT`."""
    base_primes = _primes_of([b for _, bases in terms for b in bases])
    primes = sorted(set(_auxiliary_primes()) | set(base_primes))
    result: list[list[_Modulus]] = []
    for p in primes:
        divisible = [(c, bases) for c, bases in terms if any(b % p == 0 for b in bases)]
        cap: Optional[int] = None
        for c, bases in divisible:
            v = _valuation(c, p) + sum(t*_valuation(b, p) for t, b in zip(thresholds, bases))
            cap = v if cap is None else min(cap, v)
        if cap == 0 or len(divisible) == len(terms):
            continue
        moduli: list[_Modulus] = []
        e = 1
        while p**e <= _SIEVE_MODULUS_LIMIT and (cap is None or e <= cap):
            modulus = _Modulus(terms, p, e, d)
            if modulus.period > _SIEVE_PERIOD_LIMIT:
                break
            moduli.append(modulus)
            e += 1
        if moduli:
            result.append(moduli)
    return result


def _sieve_excludes(terms: Sequence[PowerTerm], d: int, thresholds: Sequence[int]) -> bool:
    """Whether congruences prove that the sum of the terms vanishes at no
    ``m`` with ``m_k >= thresholds[k]`` for every ``k``.

    The exponents are taken modulo a common period ``L``. A modulus
    ``p**e`` is used when the terms with a base divisible by ``p`` vanish
    modulo it for all such ``m`` (their ``p``-adic valuation is at least
    ``e``) and the orders of the other bases divide ``L``: then the sum
    modulo ``p**e`` depends on ``m`` modulo ``L`` only. ``L`` grows by the
    factors of :data:`_SIEVE_SCHEDULE`; the residue vectors which pass every
    usable modulus are kept, and the answer is ``True`` when none is left
    (the method of Bertók and Hajdu [7]_)."""
    families = _sieve_moduli(terms, d, thresholds)
    used = [0]*len(families)
    period = 1
    candidates: list[tuple[int, ...]] = [tuple(0 for _ in range(d))]

    def new_moduli() -> list[_Modulus]:
        fresh: list[_Modulus] = []
        for index, moduli in enumerate(families):
            best = used[index]
            while best < len(moduli) and period % moduli[best].period == 0:
                best += 1
            if best > used[index]:
                fresh.append(moduli[best - 1])
                used[index] = best
        # the most selective moduli first: the largest
        fresh.sort(key=lambda modulus: -modulus.modulus)
        return fresh

    checks = new_moduli()
    candidates = [r for r in candidates if all(m.allows(r) for m in checks)]
    for factor in _SIEVE_SCHEDULE:
        if not candidates:
            return True
        if len(candidates)*factor**d > _SIEVE_WORK:
            return False
        previous = period
        period *= factor
        checks = new_moduli()
        lifted: list[tuple[int, ...]] = []
        for residues in candidates:
            for steps in product(range(factor), repeat=d):
                vector = tuple(r + previous*s for r, s in zip(residues, steps))
                if all(m.allows(vector) for m in checks):
                    lifted.append(vector)
        if len(lifted) > _SIEVE_CANDIDATES:
            return False
        candidates = lifted
    return not candidates


def _small_solutions(terms: Sequence[PowerTerm], d: int, size: int) -> list[Exponents]:
    return [m for m in product(range(size), repeat=d) if _power_sum(terms, m) == 0]


def _sieved_solutions(terms: Sequence[PowerTerm], d: int) -> set[Exponents]:
    """The solutions ``m >= 0`` (finitely many) of a sum of at least three
    terms: congruences show that every solution has some ``m_k`` below a
    threshold ``T``, and the equations with ``m_k = 0, ..., T - 1`` have
    one unknown less."""
    size = 6 if d <= 3 else 4
    found = _small_solutions(terms, d, size)
    start = 1 + max((min(m) for m in found), default=0)
    for threshold in sorted({start, start + 1, start + 3, 2*start + 4, 3*start + 8}):
        if not _sieve_excludes(terms, d, [threshold]*d):
            continue
        solutions: set[Exponents] = set()
        for k in range(d):
            for value in range(threshold):
                for rest in _natural_solutions(_fix_exponent(terms, k, value), d - 1):
                    solutions.add(_insert(rest, k, value))
        return solutions
    raise NotImplementedError('no congruence bounds the exponents of %s' % (list(terms),))


def _shared_primes(terms: Sequence[PowerTerm]) -> list[int]:
    """The primes dividing a base of every term (the sieve cannot use
    them)."""
    common: Optional[set[int]] = None
    for _, bases in terms:
        primes = set(_primes_of(list(bases)))
        common = primes if common is None else common & primes
    return sorted(common) if common else []


def _on_line(terms: Sequence[PowerTerm], start: Sequence[int], direction: Sequence[int]) -> set[Exponents]:
    """The solutions ``m >= 0`` on the line ``start + t*direction``: an
    interval of ``t``, or a half-line on which the sum is an exponential
    polynomial in one unknown."""
    d = len(start)
    interval = _parameter_interval(start, direction, [(0, None)]*d)
    if interval is None:
        return set()
    low, high = interval
    if low is not None and high is not None:
        points = [tuple(v + t*w for v, w in zip(start, direction)) for t in range(low, high + 1)]
        return {m for m in points if _power_sum(terms, m) == 0}
    # m = base + s*step, s >= 0
    if low is not None:
        t0, step = low, tuple(direction)
    elif high is not None:
        t0, step = high, tuple(-w for w in direction)
    else:
        raise ArithmeticError('a line in the orthant has an end')
    base = tuple(v + t0*w for v, w in zip(start, direction))
    line: list[ExponentialTerm] = []
    for c, bases in terms:
        coefficient = Fraction(c)
        ratio = Fraction(1)
        for b, e, w in zip(bases, base, step):
            coefficient *= b**e
            ratio *= Fraction(b)**w
        line.append(([coefficient], ratio))
    try:
        roots = exponential_polynomial_roots(line)
    except ValueError:
        raise NotImplementedError('infinitely many solutions')
    return {tuple(v + r*w for v, w in zip(base, step)) for r in roots if r >= 0}


def _valuation_cases(terms: Sequence[PowerTerm], d: int, primes: Sequence[int]) -> Optional[set[Exponents]]:
    """The solutions ``m >= 0`` when the primes divide a base of every
    term: at each prime the two smallest valuations of the terms are equal
    (the valuation of a sum of terms of distinct valuations is the least
    one), a linear equation in ``m`` for one of the pairs of terms. The
    equations of the chosen pairs, one for each prime, leave a point or a
    line (:func:`_on_line`). ``None`` when they leave more, or when the
    valuations of two terms agree identically at every prime."""
    alternatives: list[list[tuple[list[int], int]]] = []
    for p in primes:
        valuations = [(_valuation(c, p), [_valuation(b, p) for b in bases]) for c, bases in terms]
        equations: list[tuple[list[int], int]] = []
        useful = True
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                (r1, w1), (r2, w2) = valuations[i], valuations[j]
                row = [a - b for a, b in zip(w1, w2)]
                if not any(row):
                    if r1 == r2:
                        useful = False
                    continue
                equations.append((row, r2 - r1))
        if useful:
            alternatives.append(equations)
    if not alternatives:
        return None
    solutions: set[Exponents] = set()
    for choice in product(*alternatives):
        if any(_no_nonnegative_solution(row, r) for row, r in choice):
            continue
        found = _integer_linear_solution([row for row, _ in choice], [r for _, r in choice])
        if found is None:
            continue
        start, kernel = found
        if not kernel:
            if all(v >= 0 for v in start) and _power_sum(terms, start) == 0:
                solutions.add(tuple(start))
        elif len(kernel) == 1:
            solutions |= _on_line(terms, start, kernel[0])
        else:
            short = next(((row, r) for row, r in choice if sum(1 for w in row if w) <= 2), None)
            if short is None:
                return None
            solutions |= _reduced_by_equation(terms, d, short[0], short[1])
    return solutions


def _reduced_by_equation(terms: Sequence[PowerTerm], d: int, row: Sequence[int], r: int) -> set[Exponents]:
    """The solutions ``m >= 0`` with ``row . m = r``, an equation in one
    or two unknowns: one unknown is fixed; two with coefficients of the
    same sign have finitely many values; two of opposite signs are
    ``m_i = i0 + p*s``, ``m_j = j0 + q*s`` for ``s >= 0``, one unknown."""
    used = [k for k, w in enumerate(row) if w]
    solutions: set[Exponents] = set()
    if len(used) == 1:
        k = used[0]
        if r % row[k] == 0 and r//row[k] >= 0:
            for rest in _natural_solutions(_fix_exponent(terms, k, r//row[k]), d - 1):
                solutions.add(_insert(rest, k, r//row[k]))
        return solutions
    i, j = used
    a, b = row[i], row[j]
    if (a > 0) == (b > 0):
        if a < 0:
            a, b, r = -a, -b, -r
        for vi in range(r//a + 1 if r >= 0 else 0):
            if (r - a*vi) % b == 0:
                vj = (r - a*vi)//b
                fixed = _fix_exponent(_fix_exponent(terms, j, vj), i, vi)
                for rest in _natural_solutions(fixed, d - 2):
                    solutions.add(_insert(_insert(rest, i, vi), j, vj))
        return solutions
    if a < 0:
        a, b, r = -a, -b, -r
    # a m_i - |b| m_j = r
    g = gcd(a, -b)
    if r % g:
        return solutions
    p, q = -b//g, a//g
    start_i = next((v for v in range(p) if (a*v - r) % (-b) == 0), None)
    if start_i is None:
        return solutions
    start_j = (a*start_i - r)//(-b)
    # m_i = start_i + p*s, m_j = start_j + q*s >= 0 from s = shift on
    shift = max(0, _ceil_div(-start_j, q))
    base_i, base_j = start_i + p*shift, start_j + q*shift
    merged: list[PowerTerm] = []
    for c, bases in terms:
        rest = tuple(bases[k] for k in range(d) if k not in (i, j))
        merged.append((c*bases[i]**base_i*bases[j]**base_j, (bases[i]**p*bases[j]**q,) + rest))
    for found in _natural_solutions(merged, d - 1):
        values = list(found[1:])
        low, high = (i, base_i + p*found[0]), (j, base_j + q*found[0])
        for k, v in sorted((low, high)):
            values.insert(k, v)
        solutions.add(tuple(values))
    return solutions


def _no_nonnegative_solution(row: Sequence[int], r: int) -> bool:
    """Whether ``row . m = r`` has visibly no solution ``m >= 0``: the
    coefficients of one sign and ``r`` of the other."""
    return (all(w >= 0 for w in row) and r < 0) or (all(w <= 0 for w in row) and r > 0)


def _natural_solutions(terms: Sequence[PowerTerm], d: int) -> set[Exponents]:
    """All the ``m`` in ``N**d`` with ``sum c prod_k b_k**m_k = 0``, when
    they are finitely many (``NotImplementedError`` otherwise, or when no
    method applies)."""
    merged = _merge_power_terms(terms)
    if d == 0:
        return set() if merged else {()}
    if not merged:
        raise NotImplementedError('infinitely many solutions')
    for k in range(d):
        if all(bases[k] == 1 for _, bases in merged):
            # the sum does not depend on m_k: no solution, or infinitely many
            if _natural_solutions([(c, bases[:k] + bases[k + 1:]) for c, bases in merged], d - 1):
                raise NotImplementedError('infinitely many solutions')
            return set()
    if len(merged) == 1:
        return set()
    if len(merged) == 2:
        return _two_power_terms(merged, d)
    if d == 1:
        roots = exponential_polynomial_roots([([Fraction(c)], Fraction(bases[0])) for c, bases in merged])
        return {(n,) for n in roots if n >= 0}
    pillai_solutions = _pillai_shape(merged, d)
    if pillai_solutions is not None:
        return pillai_solutions
    shared = _shared_primes(merged)
    if shared:
        by_valuations = _valuation_cases(merged, d, shared)
        if by_valuations is not None:
            return by_valuations
    return _sieved_solutions(merged, d)


def _lcm(values: Sequence[int]) -> int:
    result = 1
    for v in values:
        result = result*v//gcd(result, v)
    return result


def _integral_terms(terms: Sequence[RationalPowerTerm]) -> list[PowerTerm]:
    """The equation multiplied by ``prod_k Q_k**m_k`` and a constant so
    that the bases and the coefficients are integers (``Q_k`` the least
    common multiple of the denominators of the bases of ``m_k``)."""
    d = len(terms[0][1]) if terms else 0
    scales = [_lcm([bases[k].denominator for _, bases in terms]) for k in range(d)]
    denominator = _lcm([c.denominator for c, _ in terms])
    result: list[PowerTerm] = []
    for c, bases in terms:
        scaled = tuple(b*s for b, s in zip(bases, scales))
        result.append((int(c*denominator), tuple(int(b) for b in scaled)))
    return result


def _ranges(bounds: Bounds) -> list[tuple[int, int]]:
    """``(offset, sign)`` pairs, the unknown being ``offset + sign*m`` for
    ``m >= 0``, which cover its range."""
    low, high = bounds
    if low is not None:
        return [(low, 1)]
    if high is not None:
        return [(high, -1)]
    return [(0, 1), (-1, -1)]


def _independent_solutions(terms: Sequence[RationalPowerTerm], bounds: Sequence[Bounds]) -> set[Exponents]:
    """The solutions (finitely many) in the given ranges, the unknowns of
    either sign split into ``n >= 0`` and ``n <= -1``."""
    d = len(bounds)
    solutions: set[Exponents] = set()
    for pieces in product(*[_ranges(b) for b in bounds]):
        shifted: list[RationalPowerTerm] = []
        for c, bases in terms:
            coefficient = c
            for (offset, _), b in zip(pieces, bases):
                coefficient *= b**offset
            shifted.append((coefficient, tuple(b**sign for (_, sign), b in zip(pieces, bases))))
        for m in _natural_solutions(_integral_terms(shifted), d):
            n = tuple(offset + sign*v for (offset, sign), v in zip(pieces, m))
            if all((low is None or v >= low) and (high is None or v <= high) for v, (low, high) in zip(n, bounds)):
                solutions.add(n)
    return solutions


#: a family of solutions ``offset + sum_j t_j*directions[j]``, the
#: parameters ``t_j`` integers, nonnegative when the flag is set
ExponentFamily = tuple[Exponents, tuple[Exponents, ...], bool]


def _rational_valuation(r: Fraction, p: int) -> int:
    return _valuation(r.numerator, p) - _valuation(r.denominator, p)


def _leading_sign(vector: Sequence[int]) -> int:
    """The sign of the first nonzero entry."""
    return next((1 if v > 0 else -1 for v in vector if v), 1)


def _ceil_div(a: int, b: int) -> int:
    """``ceil(a/b)`` for ``b > 0``."""
    return -((-a)//b)


def _parameter_interval(offset: Sequence[int], direction: Sequence[int], bounds: Sequence[Bounds]
                        ) -> Optional[tuple[Optional[int], Optional[int]]]:
    """The integers ``t`` with ``offset + t*direction`` in the ranges: an
    interval (``None`` ends unbounded), or ``None`` when it is empty."""
    low_t: Optional[int] = None
    high_t: Optional[int] = None
    for v, w, (low, high) in zip(offset, direction, bounds):
        for limit, upper in ((low, False), (high, True)):
            if limit is None:
                continue
            if w == 0:
                if (v > limit) if upper else (v < limit):
                    return None
                continue
            # v + t*w >= limit, or v + t*w <= limit (upper)
            if (w > 0) != upper:
                t = _ceil_div(limit - v, w) if w > 0 else _ceil_div(v - limit, -w)
                low_t = t if low_t is None else max(low_t, t)
            else:
                t = (limit - v)//w if w > 0 else (v - limit)//(-w)
                high_t = t if high_t is None else min(high_t, t)
    if low_t is not None and high_t is not None and low_t > high_t:
        return None
    return low_t, high_t


def power_sum_solutions(terms: Sequence[RationalPowerTerm], bounds: Sequence[Bounds]
                        ) -> tuple[set[Exponents], list[ExponentFamily]]:
    """All the integer vectors ``n`` in the given ranges with ``sum_i c_i
    prod_k b_ik**n_k = 0``, for nonzero rational coefficients ``c_i`` and
    positive rational bases ``b_ik``: the isolated solutions and the
    families.

    Dividing by the first term turns the equation into an S-unit equation
    ``u_2 + ... + u_t = -1``; for three terms it has finitely many
    solutions ``(u_2, u_3)`` (Mahler [8]_), so
    the solutions ``n`` are finitely many unless the map ``n -> (u_2,
    u_3)`` has a kernel, the directions along which all the terms scale
    alike (``2**x + 2**y = 2**z``); the kernel is split off by a
    unimodular change of the unknowns and its directions are the free
    parameters of the families. The equation without kernel is solved in
    each range ``n_k >= 0``, ``n_k <= -1`` (multiplied by powers of the
    denominators of the bases, the bases and coefficients integers) by:

    * two terms: the prime exponents of the quotient, a linear system;
    * one unknown: :func:`exponential_polynomial_roots`;
    * ``c0 + c1 a**x + c2 b**y = 0``: :func:`pillai`;
    * otherwise congruences modulo prime powers (the method of Bertók
      and Hajdu [7]_) show that some exponent is below a threshold, and
      the equations with that exponent fixed have one unknown less.

    ``NotImplementedError`` when the congruences give no bound, or for
    families on which the ranges impose more than a half-line.

    Examples
    ========

    >>> from fractions import Fraction as F
    >>> from sympy_extras.solvers.exponential_diophantine import power_sum_solutions
    >>> one = F(1)
    >>> free = (None, None)
    >>> power_sum_solutions([(one, (F(3), one, one)), (one, (one, F(4), one)), (-one, (one, one, F(5)))],
    ...                     [free, free, free])                 # 3**x + 4**y = 5**z
    ({(0, 1, 1), (2, 2, 2)}, [])
    >>> power_sum_solutions([(one, (F(2), one, one)), (one, (one, F(2), one)), (-one, (one, one, F(2)))],
    ...                     [free, free, free])                 # 2**x + 2**y = 2**z
    (set(), [((0, 0, 1), ((1, 1, 1),), False)])
    """
    merged: dict[tuple[Fraction, ...], Fraction] = {}
    for c, bases in terms:
        key = tuple(Fraction(b) for b in bases)
        if any(b <= 0 for b in key):
            raise ValueError('the bases must be positive')
        merged[key] = merged.get(key, Fraction(0)) + Fraction(c)
    items = [(c, bases) for bases, c in sorted(merged.items()) if c != 0]
    d = len(bounds)
    if not items:
        raise ValueError('the sum is identically zero')
    if len(items) == 1:
        return set(), []
    paired = _cancelling_pairs(items, bounds)
    if paired is not None:
        return paired
    first = items[0][1]
    primes = _primes_of([v for _, bases in items for b in bases for v in (b.numerator, b.denominator)])
    rows = [[_rational_valuation(bases[k], p) - _rational_valuation(first[k], p) for k in range(d)]
            for _, bases in items[1:] for p in primes]
    if not rows:
        rows = [[0]*d]
    H, U = hermite_normal_form_with_transform(rows)
    rank = sum(1 for j in range(d) if any(H[i][j] for i in range(len(rows))))
    if rank == d:
        return _independent_solutions(items, bounds), []
    # n = U y: y_0 .. y_(rank - 1) remain, the others are free (the kernel)
    reduced: list[RationalPowerTerm] = []
    for c, bases in items:
        new_bases: list[Fraction] = []
        for j in range(rank):
            value = Fraction(1)
            for k in range(d):
                value *= bases[k]**U[k][j]
            new_bases.append(value)
        reduced.append((c, tuple(new_bases)))
    # each direction with its first nonzero entry positive
    directions = tuple(tuple(U[k][j]*_leading_sign([U[i][j] for i in range(d)]) for k in range(d))
                       for j in range(rank, d))
    unbounded = all(low is None and high is None for low, high in bounds)
    if not unbounded and len(directions) > 1:
        raise NotImplementedError('a family with several parameters in a bounded range')
    families: list[ExponentFamily] = []
    points: set[Exponents] = set()
    for y in _independent_solutions(reduced, [(None, None)]*rank):
        offset = tuple(sum(U[k][j]*y[j] for j in range(rank)) for k in range(d))
        if unbounded:
            families.append((offset, directions, False))
            continue
        direction = directions[0]
        interval = _parameter_interval(offset, direction, bounds)
        if interval is None:
            continue
        low_t, high_t = interval
        if low_t is not None and high_t is not None:
            for t in range(low_t, high_t + 1):
                points.add(tuple(v + t*w for v, w in zip(offset, direction)))
        elif low_t is not None:
            families.append((tuple(v + low_t*w for v, w in zip(offset, direction)), (direction,), True))
        elif high_t is not None:
            families.append((tuple(v + high_t*w for v, w in zip(offset, direction)),
                             (tuple(-w for w in direction),), True))
        else:
            families.append((offset, (direction,), False))
    return points, families


# ---------------------------------------------------------------------------
# two cancelling pairs of powers: c*(a**x - a**z) = d*(b**w - b**y)

#: a solution ``(z, u, y, v)`` of ``c a**z (a**u - 1) = d b**y (b**v - 1)``
PairSolution = tuple[int, int, int, int]

#: the most points of the family of two cancelling pairs listed one by one
#: in a bounded range
_PAIR_POINTS = 10000


def _lifting_excess(p: int, b: int) -> int:
    """``lambda`` with ``v_p(b**v - 1) <= lambda + v_p(v)`` for every ``v >=
    1``, ``p`` a prime which does not divide ``b`` (the lifting of the
    exponent): for an odd ``p`` the valuation is 0 unless the order ``o``
    of ``b`` modulo ``p`` divides ``v``, and then it is ``v_p(b**o - 1) +
    v_p(v)`` (``p`` does not divide ``o``); for ``p = 2`` it is ``v_2(b -
    1)`` at an odd ``v`` and ``v_2(b**2 - 1) + v_2(v) - 1`` at an even one."""
    if p == 2:
        return _valuation(b*b - 1, 2) - 1
    return _valuation(b**_order_of(b % p, p, 1) - 1, p)


def _valuation_exponent(c: int, d: int, a: int, value: int) -> Optional[int]:
    """The ``z`` with ``v_p(c) + z v_p(a) = v_p(d) + v_p(value)`` at every
    prime ``p`` of ``a``, or ``None`` when there is none."""
    found: Optional[int] = None
    for p, k in factorint(a).items():
        numerator = _valuation(d, p) + _valuation(value, p) - _valuation(c, p)
        if numerator % k or (found is not None and found != numerator//k):
            return None
        found = numerator//k
    return found


def _pair_growth(c: int, d: int, a: int, b: int) -> tuple[mpmath.mpf, mpmath.mpf]:
    """``(M, e)`` with ``c a**z <= M v**e`` for every solution of ``c a**z
    (a**u - 1) = d b**y (b**v - 1)`` (``v >= 1``): at a prime ``p`` of
    ``a``, with ``k = v_p(a)``, ``k z = v_p(d) - v_p(c) + v_p(b**v - 1)
    <= v_p(d) - v_p(c) + lambda + log_p(v)`` (:func:`_lifting_excess`), so
    that ``a**z <= a**((v_p(d) - v_p(c) + lambda)/k) v**(log a/(k log
    p))``; the prime with the least exponent. Called at the working
    precision of the caller."""
    best: Optional[tuple[mpmath.mpf, mpmath.mpf]] = None
    for p, k in sorted(factorint(a).items()):
        top = mpmath.mpf(_valuation(d, p) - _valuation(c, p) + _lifting_excess(p, b))/k
        exponent = mpmath.log(a)/(k*mpmath.log(p))
        bound = c*mpmath.power(a, top)
        if best is None or (exponent, bound) < (best[1], best[0]):
            best = (bound, exponent)
    if best is None:
        raise ValueError('the base must be at least 2')
    return best


def _first_beyond(log_base: mpmath.mpf, e: mpmath.mpf, offset: mpmath.mpf) -> int:
    """The least ``N >= 1`` with ``M log_base - e log M > offset`` for every
    ``M >= N`` (the left side increases from ``M = e/log_base`` on)."""
    n = max(1, int(mpmath.ceil(e/log_base)))
    while n*log_base - e*mpmath.log(n) <= offset:
        n += 1
    return n


def _pair_baker_bound(c: int, a: int, d: int, b: int, R: mpmath.mpf, e: mpmath.mpf, kappa: mpmath.mpf) -> int:
    """``Y0``: no solution of ``c a**X - d b**Y = K`` with ``0 < |K| <= d
    b**Y/2``, ``|K| <= R (kappa Y)**e`` and ``X <= kappa Y`` has ``Y >=
    Y0``. ``Lambda = X log a - Y log b + log(c/d) = log(1 + K/(d b**Y))``
    is not zero and ``|Lambda| <= 2 |K|/(d b**Y)``; the theorem of Baker
    and Wüstholz bounds ``-log |Lambda|`` by ``C max(log(kappa Y), 1)``
    (two logarithms when ``c = d``, three otherwise). Called at the
    working precision of the caller."""
    log_a, log_b = mpmath.log(a), mpmath.log(b)
    one = mpmath.mpf(1)
    if c == d:
        constant = 18*6*8*32**4*mpmath.log(4)*max(log_a, one)*max(log_b, one)
    else:
        constant = (18*24*81*32**5*mpmath.log(6)*max(log_a, one)*max(log_b, one)
                    * max(mpmath.log(max(c, d)), one))
    offset = mpmath.log(2*R/d)
    # Y log b - offset - e log(kappa Y) <= -log |Lambda| < C max(log(kappa Y), 1):
    # the largest solution of the equality, by iteration from above
    y = mpmath.mpf(10)**60
    for _ in range(300):
        y = (constant*max(mpmath.log(kappa*y), one) + e*mpmath.log(kappa*y) + offset)/log_b
    bound = int(mpmath.ceil(y*mpmath.mpf('1.001'))) + 2
    # beyond the bound the left-hand side grows faster
    if not (bound > (constant + e)/log_b
            and bound*log_b - offset - e*mpmath.log(kappa*bound) > constant*max(mpmath.log(kappa*bound), one)):
        raise ArithmeticError('the Baker bound was not established')
    return bound


def _pair_reduced_bound(c: int, a: int, d: int, b: int, R: mpmath.mpf, e: mpmath.mpf, kappa: mpmath.mpf,
                        bound: int) -> int:
    """A bound ``Y1``, every solution of :func:`_pair_baker_bound` having
    ``Y < Y1``.

    * ``c = d``: ``|log b/log a - X/Y| = |Lambda|/(Y log a) <= 2 R (kappa
      Y)**e/(d b**Y Y log a)``; either ``X/Y`` is a convergent ``p_k/q_k``
      with ``q_k <= Y < Y0`` (Legendre), and ``1/((a_(k + 1) + 2)
      q_k**2) < |log b/log a - p_k/q_k|``, or the distance is at least
      ``1/(2 Y**2)``; in both cases ``b**Y <= 2 (A + 2) R kappa**e
      Y**(e + 1)/(d log a)``, ``A`` the largest partial quotient met
      before the denominators pass ``Y0``;
    * ``(c/d)**k = a**i b**j``: ``k Lambda = X' log a - Y' log b`` with
      ``X' = k X + i``, ``Y' = k Y - j``, the same with ``Y' <= (k +
      |j|) Y``;
    * otherwise the lemma of Baker and Davenport in the form of Dujella
      and Pethő: ``|X theta - Y + mu| <= 2 R (kappa Y)**e/(d b**Y log
      b)`` with ``theta = log a/log b``, ``mu = log(c/d)/log b``, and a
      convergent ``p/q`` of ``theta`` with ``eps = ||q mu|| - M ||q
      theta|| > 0`` (``M >= kappa Y0 >= X``) gives ``b**Y <= 2 R (kappa
      Y)**e q/(d eps log b)``.

    Called at the working precision of the caller."""
    log_a, log_b = mpmath.log(a), mpmath.log(b)
    dependence = None if c == d else _dependence(a, b, c, d)
    if c == d or dependence is not None:
        k, j = (1, 0) if dependence is None else (dependence[0], dependence[2])
        quotients = _settled_quotients(a, b, k*bound + abs(j) + 1)
        top = max(quotients[1:])
        offset = mpmath.log(2*k*(top + 2)*R*kappa**e*(k + abs(j))/(d*log_a))
        return max(abs(j) + 1, _first_beyond(log_b, e + 1, offset))
    largest_x = int(mpmath.ceil(kappa*bound)) + 1
    digits = 2*len(str(largest_x)) + 260
    with working_digits(digits):
        log_b = mpmath.log(b)
        theta = mpmath.log(a)/log_b
        mu = mpmath.log(mpmath.mpf(c)/d)/log_b
        rest = theta
        q_previous, q = 1, 0
        tried = 0
        while tried < _CONVERGENTS:
            term = int(mpmath.floor(rest))
            q_previous, q = q, term*q + q_previous
            fraction = rest - term
            if fraction == 0:
                break
            rest = 1/fraction
            if q <= 6*largest_x:
                continue
            tried += 1
            if len(str(q)) > digits//2 - 40:
                break
            eps = abs(q*mu - mpmath.nint(q*mu)) - largest_x*abs(q*theta - mpmath.nint(q*theta))
            if eps > mpmath.mpf(10)**-30:
                return _first_beyond(log_b, e, mpmath.log(2*R*kappa**e*q/(d*eps*log_b)))
    raise ArithmeticError('the reduction with the convergents of log %d/log %d fails for %d/%d' % (a, b, c, d))


def _pair_bounds(c: int, a: int, d: int, b: int) -> tuple[int, int]:
    """``(X1, Y1)``: every solution of ``c a**z (a**u - 1) = d b**y (b**v -
    1)`` with ``z, y >= 0`` and ``u, v >= 1`` has ``X = z + u < X1`` and
    ``Y = y + v < Y1``.

    It is ``c a**X - d b**Y = K`` with ``K = c a**z - d b**y``, not zero
    (otherwise ``a**u = b**v``), and ``|K| <= R N**e`` for ``N = max(X,
    Y)`` (:func:`_pair_growth`: the valuations make ``z`` and ``y``
    logarithmic in ``v`` and ``u``). When ``d b**Y < 2 |K|``, both ``c
    a**X < 3 R N**e`` and ``d b**Y < 2 R N**e``, which bounds ``N``;
    otherwise ``X <= kappa Y`` and Baker's method
    (:func:`_pair_baker_bound`, :func:`_pair_reduced_bound`)."""
    with working_digits(50):
        log_a, log_b = mpmath.log(a), mpmath.log(b)
        growth_a, e_a = _pair_growth(c, d, a, b)
        growth_b, e_b = _pair_growth(d, c, b, a)
        R = growth_a + growth_b
        e = max(e_a, e_b)
        kappa = max(mpmath.mpf(1), (log_b + abs(mpmath.log(mpmath.mpf(c)/d)) + 1)/log_a)
        small = max(_first_beyond(log_a, e, mpmath.log(3*R/c)), _first_beyond(log_b, e, mpmath.log(2*R/d)))
        bound = _pair_baker_bound(c, a, d, b, R, e, kappa)
        reduced = min(bound, _pair_reduced_bound(c, a, d, b, R, e, kappa, bound))
        return max(small, int(mpmath.ceil(kappa*reduced)) + 1), max(small, reduced)


def cancelling_pair_solutions(c: int, a: int, d: int, b: int) -> set[PairSolution]:
    r"""All the integers ``z, y`` and ``u, v >= 1`` with ``c a**z (a**u - 1)
    = d b**y (b**v - 1)``, for coprime integers ``a, b >= 2`` and ``c, d
    >= 1``: the solutions of ``c (a**x - a**z) = d (b**w - b**y)`` with
    ``x = z + u > z`` and ``w = y + v > y``, those which no cancellation of
    the two pairs gives (``2**x + 3**y = 2**z + 3**w``).

    The proof (carried out here):

    1. at a prime ``p`` of ``a``, ``p`` divides neither ``a**u - 1`` nor
       ``b``, so ``v_p(c) + z v_p(a) = v_p(d) + v_p(b**v - 1)``, and by the
       lifting of the exponent ``v_p(b**v - 1) <= lambda_p + v_p(v)``:
       ``z`` is at least a constant and at most a constant plus
       ``log_p(v)/v_p(a)``; the same for ``y`` at the primes of ``b``. The
       least values are moved to 0 (the coefficients multiplied by powers
       of ``a`` and ``b``);
    2. ``c a**X - d b**Y = K`` with ``X = z + u``, ``Y = y + v`` and ``K =
       c a**z - d b**y`` nonzero and at most polynomial in ``max(X, Y)``;
       then ``X log a - Y log b + log(c/d)`` is exponentially small in
       ``Y``, the theorem of Baker and Wüstholz bounds ``Y``, and
       continued fractions (or the lemma of Baker and Davenport) reduce
       the bound to a few dozen (:func:`_pair_bounds`);
    3. below the bound ``z`` is read off ``v`` and ``y`` off ``u`` (the
       valuations of step 1 are equalities) and every pair ``(u, v)`` is
       tried exactly.

    Examples
    ========

    >>> from sympy_extras.solvers.exponential_diophantine import cancelling_pair_solutions
    >>> sorted(cancelling_pair_solutions(1, 2, 1, 3))    # 2**z (2**u - 1) = 3**y (3**v - 1)
    [(1, 1, 0, 1), (1, 2, 1, 1), (3, 1, 0, 2), (3, 2, 1, 2), (4, 4, 1, 4)]

    The last is ``16*15 = 3*80``: ``2**8 + 3 = 2**4 + 3**5``.
    """
    if a < 2 or b < 2 or gcd(a, b) != 1:
        raise ValueError('the bases must be coprime and at least 2')
    if c < 1 or d < 1:
        raise ValueError('the coefficients must be positive')
    # the least exponents: v_p(a) z >= v_p(d) - v_p(c) at every prime of a
    z_low = max(-((_valuation(c, p) - _valuation(d, p))//k) for p, k in factorint(a).items())
    y_low = max(-((_valuation(d, q) - _valuation(c, q))//k) for q, k in factorint(b).items())
    c1 = c*a**max(z_low, 0)*b**max(-y_low, 0)
    d1 = d*b**max(y_low, 0)*a**max(-z_low, 0)
    common = gcd(c1, d1)
    c1, d1 = c1//common, d1//common
    try:
        x_bound, y_bound = _pair_bounds(c1, a, d1, b)
    except ArithmeticError as error:
        raise NotImplementedError(str(error))
    # z from v and y from u by the valuations, z, y >= 0 after the shift
    by_v: list[tuple[int, int]] = []
    for v in range(1, y_bound + 1):
        z = _valuation_exponent(c1, d1, a, b**v - 1)
        if z is not None and z >= 0:
            by_v.append((v, z))
    by_u: list[tuple[int, int, int]] = []
    for u in range(1, x_bound + 1):
        y = _valuation_exponent(d1, c1, b, a**u - 1)
        if y is not None and y >= 0:
            by_u.append((u, y, d1*b**y))
    solutions: set[PairSolution] = set()
    for v, z in by_v:
        left, right = c1*a**z, b**v - 1
        for u, y, scale in by_u:
            if left*(a**u - 1) == scale*right:
                solutions.add((z + z_low, u, y + y_low, v))
    return solutions


def _interval_pieces(low: Optional[int], high: Optional[int]) -> list[tuple[int, int, bool]]:
    """The integers of an interval as ``(start, step, nonnegative)``: single
    values (``step = 0``), a half-line ``start + step*t`` with ``t >= 0``,
    or the line ``t`` (``nonnegative`` false)."""
    if low is not None and high is not None:
        if high - low > _PAIR_POINTS:
            raise NotImplementedError('a family of two cancelling pairs in a wide bounded range')
        # empty when low > high
        return [(v, 0, True) for v in range(low, high + 1)]
    if low is not None:
        return [(low, 1, True)]
    if high is not None:
        return [(high, -1, True)]
    return [(0, 1, False)]


def _meet(first: Bounds, second: Bounds) -> Bounds:
    lows = [v for v in (first[0], second[0]) if v is not None]
    highs = [v for v in (first[1], second[1]) if v is not None]
    return (max(lows) if lows else None, min(highs) if highs else None)


def _cancelling_pairs(items: Sequence[RationalPowerTerm], bounds: Sequence[Bounds]
                      ) -> Optional[tuple[set[Exponents], list[ExponentFamily]]]:
    """The solutions of ``c1 a**x + c2 a**z + c3 b**y + c4 b**w = 0`` (four
    unknowns, one in each term) when each pair can cancel, ``-c2/c1`` a
    power of ``a`` and ``-c4/c3`` one of ``b``: after shifting ``z`` and
    ``w`` it is ``C (a**P - a**Q) = D (b**S - b**R)``, ``C, D > 0``. The
    pairs cancel on the family ``P = Q``, ``R = S``; every other solution
    has ``P > Q`` and ``S > R`` or ``P < Q`` and ``S < R``, given by
    :func:`cancelling_pair_solutions`. ``None`` for other shapes (the
    sieve cannot bound the exponents of these: the family has them all
    large); ``NotImplementedError`` for bases with a common prime."""
    d = len(bounds)
    if len(items) != 4 or d != 4:
        return None
    # each term: one unknown m_k = sigma_k n_k + tau_k with an integer base
    unknown: list[int] = []
    bases: list[int] = []
    sigma = [1]*d
    for c, term_bases in items:
        used = [k for k in range(d) if term_bases[k] != 1]
        if len(used) != 1:
            return None
        value = term_bases[used[0]]
        if value < 1:
            value, sigma[used[0]] = 1/value, -1
        if value.denominator != 1:
            return None
        unknown.append(used[0])
        bases.append(value.numerator)
    a = bases[0]
    first = [i for i in range(4) if bases[i] == a]
    second = [i for i in range(4) if bases[i] != a]
    if sorted(unknown) != list(range(d)) or len(first) != 2 or len(set(bases)) != 2:
        return None
    b = bases[second[0]]
    tau = [0]*d
    coefficients: list[Fraction] = []
    for (i, j), base in ((first, a), (second, b)):
        ratio = -items[j][0]/items[i][0]
        if ratio <= 0:
            return None
        if ratio.denominator == 1:
            shift = _exponent_of(ratio.numerator, base)
        elif ratio.numerator == 1:
            power = _exponent_of(ratio.denominator, base)
            shift = None if power is None else -power
        else:
            shift = None
        if shift is None:
            return None
        # c_j base**m_j = -c_i base**(m_j + shift)
        tau[unknown[j]] = shift
        coefficients.append(items[i][0])
    if gcd(a, b) != 1:
        raise NotImplementedError('two cancelling pairs of powers of bases with a common prime')
    scale = _lcm([coefficients[0].denominator, coefficients[1].denominator])
    C, D = int(coefficients[0]*scale), int(coefficients[1]*scale)
    P, Q = unknown[first[0]], unknown[first[1]]
    R, S = unknown[second[0]], unknown[second[1]]
    if C < 0:
        C, P, Q = -C, Q, P
    if D < 0:
        D, R, S = -D, S, R
    common = gcd(C, D)
    C, D = C//common, D//common
    # the ranges of the m_k
    ranges: list[Bounds] = []
    for k, (low, high) in enumerate(bounds):
        if sigma[k] == 1:
            ranges.append((None if low is None else low + tau[k], None if high is None else high + tau[k]))
        else:
            ranges.append((None if high is None else tau[k] - high, None if low is None else tau[k] - low))

    def original(m: Sequence[int]) -> Exponents:
        return tuple(sigma[k]*(m[k] - tau[k]) for k in range(d))

    def inside(m: Sequence[int]) -> bool:
        return all((low is None or v >= low) and (high is None or v <= high) for v, (low, high) in zip(m, ranges))

    points: set[Exponents] = set()
    for z, u, y, v in cancelling_pair_solutions(C, a, D, b):
        for p_value, q_value, r_value, s_value in ((z + u, z, y, y + v), (z, z + u, y + v, y)):
            m = [0]*d
            m[P], m[Q], m[R], m[S] = p_value, q_value, r_value, s_value
            if inside(m):
                points.add(original(m))
    # the family P = Q = s, R = S = t
    families: list[ExponentFamily] = []
    s_pieces = _interval_pieces(*_meet(ranges[P], ranges[Q]))
    t_pieces = _interval_pieces(*_meet(ranges[R], ranges[S]))
    if len(s_pieces)*len(t_pieces) > _PAIR_POINTS:
        raise NotImplementedError('a family of two cancelling pairs in a wide bounded range')
    rays = any(step and nonnegative for _, step, nonnegative in s_pieces + t_pieces)

    def split(pieces: list[tuple[int, int, bool]]) -> list[tuple[int, int, bool]]:
        if rays and pieces == [(0, 1, False)]:
            return [(0, 1, True), (-1, -1, True)]
        return pieces

    for (s0, s_step, s_flag), (t0, t_step, t_flag) in product(split(s_pieces), split(t_pieces)):
        m0 = [0]*d
        m0[P], m0[Q], m0[R], m0[S] = s0, s0, t0, t0
        offset = original(m0)
        directions: list[Exponents] = []
        for step, pair in ((s_step, (P, Q)), (t_step, (R, S))):
            if step:
                directions.append(tuple(sigma[k]*step if k in pair else 0 for k in range(d)))
        if not directions:
            points.add(offset)
            continue
        flags = [flag for step, flag in ((s_step, s_flag), (t_step, t_flag)) if step]
        # the parameters in the order of the unknowns
        directions.sort(key=lambda direction: next(k for k, v in enumerate(direction) if v))
        families.append((offset, tuple(directions), all(flags)))
    return points, families


# ---------------------------------------------------------------------------
# Ramanujan–Nagell equations X**2 + D = K*c**n

#: the largest search for the fundamental solutions of a Pell equation by
#: Nagell's bounds (beyond it they are those of the LMM algorithm)
_PELL_SEARCH = 200000


def _fundamental_unit(R: int) -> tuple[int, int]:
    """The least ``(T, V)``, ``T, V > 0``, with ``T**2 - R V**2 = 1``
    (``R > 0`` not a square): the first convergent of the continued
    fraction of ``sqrt(R)`` of norm 1."""
    a0 = isqrt(R)
    m, d, a = 0, 1, a0
    p_previous, p = 1, a0
    q_previous, q = 0, 1
    while p*p - R*q*q != 1:
        m = d*a - m
        d = (R - m*m)//d
        a = (a0 + m)//d
        p_previous, p = p, a*p + p_previous
        q_previous, q = q, a*q + q_previous
    return p, q


def _pell_representatives(R: int, N: int, unit: tuple[int, int]) -> list[tuple[int, int]]:
    """Solutions ``(x, y)``, ``x, y >= 0``, of ``x**2 - R y**2 = N``
    (``N != 0``) among which, up to the signs of ``x`` and ``y``, is one of
    every class (the solutions of a class are the products with the powers
    of the fundamental unit). By Nagell's theorem every class has one with
    ``y**2 <= V**2 |N|/(2 (T + 1))`` for ``N > 0`` and ``y**2 <= V**2
    |N|/(2 (T - 1))`` for ``N < 0``, ``T + V sqrt(R)`` the fundamental
    unit [9]_; when that is too many values of ``y`` the fundamental
    solutions are those of the LMM algorithm (:func:`~sympy_extras.solvers.diophantine.diop_DN`)."""
    T, V = unit
    limit = isqrt(V*V*abs(N)//(2*(T + 1) if N > 0 else 2*(T - 1))) + 1
    if limit > _PELL_SEARCH:
        return [(abs(x), abs(y)) for x, y in _diop_DN(R, N)]
    found: list[tuple[int, int]] = []
    for y in range(limit + 1):
        square = N + R*y*y
        if square >= 0:
            x = isqrt(square)
            if x*x == square:
                found.append((x, y))
    return found


def _quadratic_height(P: Fraction, Q: Fraction, R: int, root: mpmath.mpf) -> mpmath.mpf:
    """The absolute logarithmic height of ``P + Q sqrt(R)`` (``R`` not a
    square, ``root`` its square root at the working precision)."""
    if Q == 0:
        return mpmath.log(max(abs(P.numerator), P.denominator))
    trace, norm = 2*P, P*P - R*Q*Q
    leading = trace.denominator*norm.denominator//gcd(trace.denominator, norm.denominator)
    p_value = mpmath.mpf(P.numerator)/P.denominator
    q_value = mpmath.mpf(Q.numerator)/Q.denominator
    value = p_value + q_value*root
    conjugate = p_value - q_value*root
    measure = leading*max(1, abs(value))*max(1, abs(conjugate))
    return mpmath.log(measure)/2


def _pell_power_bound(gamma: tuple[int, int], unit: tuple[int, int], R: int, c: int) -> int:
    """A bound on the ``k >= 0`` for which the coefficient ``U_k`` of
    ``sqrt(R)`` in ``gamma*eps**k`` is a power ``c**m`` (``gamma = a + b
    sqrt(R) > 0`` of norm ``N != 0``, ``eps = T + V sqrt(R)``).

    ``U_k = (gamma eps**k - gammabar eps**-k)/(2 sqrt(R))``, so ``Lambda =
    log(gamma/(2 sqrt(R))) + k log(eps) - m log(c) = log(1 + delta)`` with
    ``|delta| <= |gammabar| eps**-k/(2 sqrt(R))``, not zero. The theorem of
    Baker and Wüstholz for three logarithms in the real quadratic field
    bounds ``k``; the lemma of Baker and Davenport in the form of Dujella
    and Pethő, with the convergents of ``log(eps)/log(c)``, reduces the
    bound."""
    a, b = gamma
    T, V = unit
    norm = a*a - R*b*b
    with working_digits(60):
        root = mpmath.sqrt(R)
        g, gbar = a + b*root, a - b*root
        log_eps = mpmath.log(T + V*root)
        log_c = mpmath.log(c)
        alpha = g/(2*root)
        # beyond k1 the estimate |Lambda| <= 2 |delta| holds
        first = max(0, int(mpmath.ceil(mpmath.log(abs(gbar)/root)/log_eps)) + 1)
        h_alpha = _quadratic_height(Fraction(b, 2), Fraction(a, 2*R), R, root)
        heights = (max(h_alpha, abs(mpmath.log(alpha))/2, mpmath.mpf(1)/2), max(log_eps/2, mpmath.mpf(1)/2),
                   max(log_c, mpmath.mpf(1)/2))
        constant = 18*24*81*mpmath.mpf(64)**5*mpmath.log(12)*heights[0]*heights[1]*heights[2]
        kappa = max(mpmath.mpf(1), (log_eps + max(mpmath.mpf(0), mpmath.log((abs(g) + abs(gbar))/(2*root))))/log_c)
        offset = mpmath.log(abs(gbar)/root)
        k = mpmath.mpf(10)**40
        for _ in range(300):
            k = (constant*max(mpmath.log(kappa*k), mpmath.mpf(1)) + offset)/log_eps
        bound = int(mpmath.ceil(k*mpmath.mpf('1.001'))) + 2
        if not (bound*log_eps - offset > constant*max(mpmath.log(kappa*bound), 1)
                and log_eps > constant/bound):
            raise ArithmeticError('the Baker bound was not established')
    if norm == 0:
        raise ValueError('gamma must have a nonzero norm')
    relation = _multiplicative_relation(Fraction(b, 2), Fraction(a, 2*R), R, c, unit)
    if relation is not None:
        return max(_two_logarithms_bound(a, b, unit, R, c, bound, relation), first)
    reduced = bound
    for _ in range(4):
        smaller = _dujella_petho(a, b, unit, R, c, reduced)
        if smaller >= reduced:
            break
        reduced = smaller
    return max(reduced, first)


#: an element ``P + Q sqrt(R)`` of a real quadratic field
_Quadratic = tuple[Fraction, Fraction]


def _quadratic_product(x: _Quadratic, y: _Quadratic, R: int) -> _Quadratic:
    return x[0]*y[0] + R*x[1]*y[1], x[0]*y[1] + x[1]*y[0]


def _quadratic_power(x: _Quadratic, n: int, R: int) -> _Quadratic:
    if n < 0:
        # the inverse of P + Q sqrt(R) is its conjugate over its norm
        norm = x[0]*x[0] - R*x[1]*x[1]
        x, n = (x[0]/norm, -x[1]/norm), -n
    result: _Quadratic = (Fraction(1), Fraction(0))
    for _ in range(n):
        result = _quadratic_product(result, x, R)
    return result


#: the largest exponent tried in a multiplicative relation
_RELATION_EXPONENT = 64


def _multiplicative_relation(P: Fraction, Q: Fraction, R: int, c: int, unit: tuple[int, int]
                             ) -> Optional[tuple[int, int, int]]:
    """``(p, i, j)`` with ``p > 0`` and ``alpha**p = +-eps**i * c**j``
    exactly, for ``alpha = P + Q sqrt(R)`` and ``eps = T + V sqrt(R)``;
    ``None`` when there is none. Taking norms, ``N(alpha)**p = c**(2 j)``
    fixes ``j/p``; then ``alpha**p/c**j`` must be a unit, a power of
    ``eps`` up to sign (for ``p`` or ``2 p``, as ``eps`` may be the square
    of the fundamental unit)."""
    norm = abs(P*P - R*Q*Q)
    primes = set(factorint(c))
    exponent: Optional[Fraction] = None
    if any(prime not in primes for value in (norm.numerator, norm.denominator) for prime in factorint(value)):
        return None
    for prime in primes:
        ratio = Fraction(_rational_valuation(norm, prime), 2*_valuation(c, prime))
        if exponent is not None and ratio != exponent:
            return None
        exponent = ratio
    if exponent is None:
        return None
    T, V = unit
    eps: _Quadratic = (Fraction(T), Fraction(V))
    with working_digits(40):
        log_eps = mpmath.log(T + V*mpmath.sqrt(R))
    for p in (exponent.denominator, 2*exponent.denominator):
        if p > _RELATION_EXPONENT:
            return None
        j = int(exponent*p)
        beta = _quadratic_power((P, Q), p, R)
        beta = (beta[0]/Fraction(c)**j, beta[1]/Fraction(c)**j)
        with working_digits(40):
            size = abs(mpmath.mpf(beta[0].numerator)/beta[0].denominator
                       + mpmath.mpf(beta[1].numerator)/beta[1].denominator*mpmath.sqrt(R))
            if size == 0:
                return None
            i = int(mpmath.nint(mpmath.log(size)/log_eps))
        power = _quadratic_power(eps, i, R)
        if beta == power or beta == (-power[0], -power[1]):
            return p, i, j
    return None


def _ratio_quotients(R: int, unit: tuple[int, int], c: int, limit: int) -> list[int]:
    """The partial quotients ``a_0, ..., a_N`` of ``log(eps)/log(c)``,
    ``q_N`` the first denominator above ``limit``, the same at twice the
    precision."""
    T, V = unit
    digits = 3*len(str(limit)) + 60
    results: list[list[int]] = []
    for working in (digits, 2*digits):
        with working_digits(working):
            theta = mpmath.log(T + V*mpmath.sqrt(R))/mpmath.log(c)
            quotients: list[int] = []
            q_previous, q = 1, 0
            while q <= limit:
                term = int(mpmath.floor(theta))
                quotients.append(term)
                q_previous, q = q, term*q + q_previous
                fraction = theta - term
                if fraction == 0:
                    raise ArithmeticError('the continued fraction ended')
                theta = 1/fraction
            results.append(quotients)
    if results[0] != results[1]:
        raise ArithmeticError('the partial quotients of log(eps)/log(%d) are not settled' % c)
    return results[0]


def _two_logarithms_bound(a: int, b: int, unit: tuple[int, int], R: int, c: int, bound: int,
                          relation: tuple[int, int, int]) -> int:
    """The bound of :func:`_pell_power_bound` when ``alpha**p = +-eps**i
    c**j``: ``p Lambda = K log(eps) - M log(c)`` with ``K = p k + i``, ``M
    = p m - j``, so ``|theta - M/K| <= p |gammabar| eps**-k/(sqrt(R) K
    log(c))``. Either the right-hand side is at least ``1/(2 K**2)``, or
    ``M/K`` is a convergent of ``theta = log(eps)/log(c)`` with denominator
    at most ``K`` and then ``1/((A + 2) K**2)`` is below it, ``A`` the
    largest partial quotient before the denominators pass ``p bound +
    |i|``."""
    p, i, _ = relation
    largest = p*bound + abs(i)
    quotients = _ratio_quotients(R, unit, c, largest)
    top = max(quotients[1:], default=1)
    T, V = unit
    with working_digits(50):
        root = mpmath.sqrt(R)
        log_eps = mpmath.log(T + V*root)
        weight = p*abs(a - b*root)/(root*mpmath.log(c))
        # eps**k < weight*(top + 2)*K with K <= largest
        convergent = int(mpmath.ceil(mpmath.log(weight*(top + 2)*largest)/log_eps)) + 1
    # eps**k <= 2 weight K: false from some k on, and for every larger k
    # once false at k >= 1 (eps >= 2 grows faster than p*k + |i| + 1)
    k = 1
    while True:
        with working_digits(50):
            if (T + V*root)**k > 2*weight*(p*k + abs(i) + 1):
                break
        k += 1
    return max(convergent, k, abs(i) + 1)


def _dujella_petho(a: int, b: int, unit: tuple[int, int], R: int, c: int, bound: int) -> int:
    """The bound on ``k`` of :func:`_pell_power_bound` reduced from
    ``bound`` by a convergent ``p/q`` of ``theta = log(eps)/log(c)`` with
    ``q > 6 bound`` and ``eps0 = ||q mu|| - bound ||q theta|| > 0``,
    ``mu = log(gamma/(2 sqrt(R)))/log(c)``: no solution of ``|k theta - m +
    mu| < A eps**-k`` has ``log(A q/eps0)/log(eps) <= k <= bound``. The
    same bound at twice the precision is required."""
    results = []
    for digits in (2*len(str(bound)) + 80, 4*len(str(bound)) + 160):
        results.append(_dujella_petho_at(a, b, unit, R, c, bound, digits))
    if results[0] != results[1]:
        raise ArithmeticError('the reduction is not settled at %d digits' % (4*len(str(bound)) + 160))
    return results[0]


def _dujella_petho_at(a: int, b: int, unit: tuple[int, int], R: int, c: int, bound: int, digits: int) -> int:
    T, V = unit
    with working_digits(digits):
        root = mpmath.sqrt(R)
        g, gbar = a + b*root, a - b*root
        log_eps = mpmath.log(T + V*root)
        log_c = mpmath.log(c)
        theta = log_eps/log_c
        mu = mpmath.log(g/(2*root))/log_c
        weight = abs(gbar)/(root*log_c)
        rest = theta
        q_previous, q = 1, 0
        tried = 0
        while tried < _CONVERGENTS:
            term = int(mpmath.floor(rest))
            q_previous, q = q, term*q + q_previous
            fraction = rest - term
            if fraction == 0:
                break
            rest = 1/fraction
            if q <= 6*bound:
                continue
            tried += 1
            if len(str(q)) > digits//2 - 30:
                break
            eps0 = abs(q*mu - mpmath.nint(q*mu)) - bound*abs(q*theta - mpmath.nint(q*theta))
            if eps0 > mpmath.mpf(10)**-25:
                return max(0, int(mpmath.floor(mpmath.log(weight*q/eps0)/log_eps)) + 1)
    raise ArithmeticError('the reduction with the convergents of log(eps)/log(%d) fails' % c)


def _pell_powers(R: int, N: int, c: int) -> set[tuple[int, int]]:
    """All the ``(X, m)``, ``X >= 0``, ``m >= 0``, with ``X**2 - R
    c**(2 m) = N``, for ``R > 0`` not a square and ``N != 0``: the
    coefficient of ``sqrt(R)`` along each class of solutions of ``X**2 -
    R U**2 = N`` (a binary recurrence) is a power of ``c`` for finitely
    many terms, all below :func:`_pell_power_bound`."""
    unit = _fundamental_unit(R)
    T, V = unit
    starts = {(sa*x, sb*y) for x, y in _pell_representatives(R, N, unit) for sa in (1, -1) for sb in (1, -1)}
    found: set[tuple[int, int]] = set()
    for a, b in sorted(starts):
        positive = a > 0 if b == 0 else (b > 0 if a == 0 else
                                         (a > 0 and b > 0) or (a > 0 and a*a > R*b*b) or (b > 0 and R*b*b > a*a))
        if positive:
            limit: Optional[int] = _pell_power_bound((a, b), unit, R, c)
        else:
            # gamma < 0: U_k is eventually negative and stays so
            limit = None
        k = 0
        while True:
            if b > 0:
                m = _exponent_of(b, c)
                if m is not None:
                    found.add((abs(a), m))
            if limit is not None and k >= limit:
                break
            if limit is None and b < 0:
                break
            a, b = a*T + R*b*V, a*V + b*T
            k += 1
    return found


def ramanujan_nagell(D: int, K: int, c: int) -> list[tuple[int, int]]:
    """All the pairs of integers ``X >= 0``, ``n >= 0`` with ``X**2 + D =
    K*c**n``, for integers ``D != 0``, ``K != 0`` and ``c >= 2``, sorted.

    The list is complete. With ``n = 2 m + s``, ``s`` in ``{0, 1}``, the
    equation is ``X**2 - R U**2 = -D`` with ``R = K c**s`` and ``U =
    c**m``: when ``R`` is a square, ``(sqrt(R) U - X)(sqrt(R) U + X) = D``
    leaves finitely many cases; otherwise the solutions of the Pell
    equation are finitely many classes of binary recurrences (Nagell's
    bounds for their fundamental solutions), and a term of one of them is
    a power of ``c`` only below a bound given by the theorem of Baker and
    Wüstholz for three logarithms (``U_k = c**m`` makes ``log(gamma/(2
    sqrt(R))) + k log(eps) - m log(c)`` exponentially small), reduced by
    the lemma of Baker and Davenport (Dujella and Pethő); the terms below
    the bound are computed exactly. For ``K < 0``, ``|K| c**n <= -D``.

    Examples
    ========

    >>> from sympy_extras.solvers.exponential_diophantine import ramanujan_nagell
    >>> ramanujan_nagell(7, 1, 2)              # Ramanujan's x**2 + 7 = 2**n
    [(1, 3), (3, 4), (5, 5), (11, 7), (181, 15)]
    >>> ramanujan_nagell(-1, 1, 2)             # x**2 - 1 = 2**n
    [(3, 3)]
    >>> ramanujan_nagell(2, 1, 3)              # x**2 + 2 = 3**n
    [(1, 1), (5, 3)]
    """
    if c < 2:
        raise ValueError('the base must be at least 2')
    if D == 0 or K == 0:
        raise ValueError('D and K must not be zero')
    found: set[tuple[int, int]] = set()
    if K < 0:
        n, power = 0, -K
        while power <= -D:
            X = isqrt(-D - power)
            if X*X == -D - power:
                found.add((X, n))
            n, power = n + 1, power*c
        return sorted(found)
    for s in (0, 1):
        R = K*c**s
        r = isqrt(R)
        if r*r == R:
            for f in divisors(abs(D)):
                for sign in (1, -1):
                    low, high = sign*f, D//(sign*f)
                    if low > high or (low + high) % (2*r):
                        continue
                    U, X = (low + high)//(2*r), (high - low)//2
                    m = _exponent_of(U, c)
                    if m is not None:
                        found.add((X, 2*m + s))
            continue
        for X, m in _pell_powers(R, -D, c):
            found.add((X, 2*m + s))
    return sorted(found)
