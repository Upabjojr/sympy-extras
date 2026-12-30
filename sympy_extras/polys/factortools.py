r"""Factorisation of dense univariate polynomials over ``ZZ`` and ``QQ``:
Zassenhaus' algorithm, van Hoeij's recombination.

For a primitive square-free $f \in \mathbb{Z}[x]$ with leading coefficient
$l$: a prime $p$ not dividing $l$ such that $f$ stays square-free modulo
$p$ is chosen (among the first few such primes, the one giving the fewest
modular factors), $f$ is factored over $GF(p)$
(:mod:`sympy_extras.polys.galoistools`), the factorisation $f \equiv l
f_1 \cdots f_r \pmod p$ is lifted to a modulus $m = p^{2^j}$ above twice
the Mignotte bound $B = \sqrt{n + 1}\, 2^n \|f\|_\infty |l|$ by quadratic
Hensel lifting (pairs of factors, the list split in halves recursively),
and the true factors are found by trial division of the primitive parts
of $l \prod_{i \in S} f_i \bmod m$ (symmetric residues) for the subsets
$S$ of increasing size up to half the remaining factors; from ten modular
factors on, by van Hoeij's lattice reduction instead (the knapsack of the
logarithmic derivatives of the modular factors, fed gradually: see
:func:`dup_zz_van_hoeij`). Over $\mathbb{Q}$ the denominators are cleared
first. The square-free decomposition comes first, so that each square-free
part is factored once.

Examples
========

>>> from fractions import Fraction
>>> from sympy_extras.polys.domains import ZZ, QQ
>>> from sympy_extras.polys.factortools import dup_zz_factor, dup_qq_factor, dup_zz_hensel_lift
>>> dup_zz_factor([2, 0, -8], ZZ)
(2, [([1, -2], 1), ([1, 2], 1)])
>>> dup_zz_factor([1, 0, 0, 0, 1], ZZ)
(1, [([1, 0, 0, 0, 1], 1)])
>>> dup_zz_factor([-1, 0, 2, 0, -1], ZZ)
(-1, [([1, -1], 2), ([1, 1], 2)])
>>> dup_qq_factor([Fraction(1, 2), Fraction(0), Fraction(-2)], QQ)
(Fraction(1, 2), [([Fraction(1, 1), Fraction(-2, 1)], 1), ([Fraction(1, 1), Fraction(2, 1)], 1)])

References
==========

.. [1] J. von zur Gathen, J. Gerhard, *Modern Computer Algebra*, 3rd ed.,
       Cambridge University Press, 2013, Chapter 15 (Hensel lifting,
       Algorithms 15.10 and 15.17; Zassenhaus' algorithm, 15.19; the
       Mignotte bound, Corollary 6.33).
.. [2] H. Zassenhaus, *On Hensel factorization I*, Journal of Number
       Theory 1 (1969), 291-311.
.. [3] K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
       Algebra*, Kluwer, 1992, Chapter 8.
.. [4] M. van Hoeij, *Factoring polynomials and the knapsack problem*,
       Journal of Number Theory 95 (2002), 167-189; W. Hart, M. van Hoeij,
       A. Novocin, *Practical polynomial factoring in polynomial time*,
       ISSAC 2011, 163-170 (see :func:`dup_zz_van_hoeij`).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from math import isqrt
from typing import Optional

from .densearith import dup_add, dup_div, dup_max_norm, dup_mul, dup_mul_ground, dup_sub
from .densebasic import dup_LC, dup_convert, dup_degree
from .densetools import dup_clear_denoms, dup_decompose_content, dup_diff, dup_monic, dup_primitive, dup_shift, dup_trunc
from .domains.algebraicfield import AlgebraicField
from .domains.finitefield import FiniteField
from .domains.integerring import IntegerRing, ZZ
from .domains.rationalfield import QQ, RationalField
from .euclidtools import dup_gcd, dup_gcdex
from .galoistools import gf_ddf, gf_factor_sqf
from .lattice import lll_reduction
from .sqfreetools import dup_sqf_list, dup_sqf_p

__all__ = ['dup_zz_factor', 'dup_zz_factor_sqf', 'dup_qq_factor', 'dup_zz_mignotte_bound', 'dup_zz_hensel_step',
           'dup_zz_hensel_lift', 'dup_zz_zassenhaus', 'dup_zz_van_hoeij', 'dup_zz_irreducible_p', 'dup_ext_sqf_norm', 'dup_ext_factor',
           'dup_zz_cyclotomic_poly', 'dup_zz_cyclotomic_factor']

#: how many good primes are tried, keeping the one with the fewest factors
_PRIMES_TRIED = 5
#: from this number of modular factors on, the factors are recombined by
#: lattice reduction (van Hoeij) rather than by the subset search
_KNAPSACK_THRESHOLD = 10
#: how many times the lifting is squared before van Hoeij's recombination
#: gives up for the subset search
_KNAPSACK_LIFTS = 4
#: the fewest bits of a coefficient fed to the knapsack lattice at a time
#: (``r`` bits for ``r`` modular factors when that is more)
_KNAPSACK_MIN_BITS = 16


def dup_zz_mignotte_bound(f: list[int], K: IntegerRing) -> int:
    """``sqrt(n + 1) 2**n ||f||_inf |lc(f)|``, a bound on the absolute
    values of the coefficients of ``lc(f) g`` for every factor ``g`` of
    ``f`` (Mignotte)."""
    n = dup_degree(f)
    return (isqrt(n + 1) + 1)*2**n*dup_max_norm(f, K)*K.abs(dup_LC(f, K))


def _primes() -> list[int]:
    """Primes to try, in order."""
    found: list[int] = []
    candidate = 2
    while len(found) < 60:
        if all(candidate % q for q in found):
            found.append(candidate)
        candidate += 1
    return found


def dup_zz_hensel_step(m: int, f: list[int], g: list[int], h: list[int], s: list[int], t: list[int]
                       ) -> tuple[list[int], list[int], list[int], list[int]]:
    """One quadratic Hensel step: from ``f = g h``, ``s g + t h = 1``
    modulo ``m`` (``h`` monic, ``deg s < deg h``, ``deg t < deg g``) to
    the same congruences modulo ``m**2``."""
    M = m*m
    e = dup_trunc(dup_sub(f, dup_mul(g, h, ZZ), ZZ), M, ZZ)
    q, r = _div_trunc(dup_mul(s, e, ZZ), h, M)
    g1 = dup_trunc(dup_add(dup_add(g, dup_mul(t, e, ZZ), ZZ), dup_mul(q, g, ZZ), ZZ), M, ZZ)
    h1 = dup_trunc(dup_add(h, r, ZZ), M, ZZ)
    b = dup_trunc(dup_sub(dup_add(dup_mul(s, g1, ZZ), dup_mul(t, h1, ZZ), ZZ), [1], ZZ), M, ZZ)
    c, d = _div_trunc(dup_mul(s, b, ZZ), h1, M)
    s1 = dup_trunc(dup_sub(s, d, ZZ), M, ZZ)
    t1 = dup_trunc(dup_sub(dup_sub(t, dup_mul(t, b, ZZ), ZZ), dup_mul(c, g1, ZZ), ZZ), M, ZZ)
    return g1, h1, s1, t1


def _div_trunc(f: list[int], h: list[int], M: int) -> tuple[list[int], list[int]]:
    """The quotient and the remainder of ``f`` by ``h`` over ``ZZ``
    reduced modulo ``M`` (symmetric residues); reduced along the way when
    ``h`` is monic."""
    if h and h[0] == 1:
        q, r = _dup_div_monic_mod(f, h, M)
    else:
        q, r = dup_div(f, h, ZZ)
    return dup_trunc(q, M, ZZ), dup_trunc(r, M, ZZ)


def _lift_pair(f: list[int], g: list[int], h: list[int], p: int, target: int) -> tuple[list[int], list[int], int]:
    """``f = g h`` modulo ``p`` lifted to modulus ``m = p**(2**j) >=
    target``; ``h`` monic. Returns ``(g, h, m)``."""
    F = FiniteField(p)
    gp = dup_convert(g, ZZ, F)
    hp = dup_convert(h, ZZ, F)
    sp, tp, one = dup_gcdex(gp, hp, F)
    if dup_degree(one) != 0:
        raise ValueError('the modular factors are not coprime')
    s = dup_trunc(dup_convert(sp, F, ZZ), p, ZZ)
    t = dup_trunc(dup_convert(tp, F, ZZ), p, ZZ)
    g, h = dup_trunc(g, p, ZZ), dup_trunc(h, p, ZZ)
    m = p
    while m < target:
        g, h, s, t = dup_zz_hensel_step(m, f, g, h, s, t)
        m = m*m
    return g, h, m


def dup_zz_hensel_lift(p: int, f: list[int], factors: list[list[int]], target: int) -> tuple[list[list[int]], int]:
    """The factorisation ``f = lc(f) f_1 ... f_r`` modulo ``p`` (monic
    ``f_i``) lifted to a modulus ``m = p**(2**j) >= target``: the lifted
    monic factors and ``m`` (multifactor lifting by halves)."""
    r = len(factors)
    lc = dup_LC(f, ZZ)
    if r == 1:
        # f = lc f_1: the factor is f made monic modulo m
        m = p
        while m < target:
            m = m*m
        inverse = pow(lc % m, -1, m)
        return [dup_trunc(dup_mul_ground(f, inverse, ZZ), m, ZZ)], m
    k = r//2
    F = FiniteField(p)
    g = [lc % p] if lc % p else []
    for factor in factors[:k]:
        g = dup_mul(g, dup_convert(factor, ZZ, F), F)
    h: list[int] = [1]
    for factor in factors[k:]:
        h = dup_mul(h, dup_convert(factor, ZZ, F), F)
    g_lifted, h_lifted, m = _lift_pair(f, dup_convert(g, F, ZZ), dup_convert(h, F, ZZ), p, target)
    left, _ = dup_zz_hensel_lift(p, g_lifted, factors[:k], target)
    right, _ = dup_zz_hensel_lift(p, h_lifted, factors[k:], target)
    return left + right, m


def _good_prime(f: list[int]) -> tuple[int, list[list[int]]]:
    """A prime not dividing the leading coefficient modulo which ``f``
    stays square-free, with the modular factors; the one with the fewest
    factors among the first few (counted from the distinct-degree
    factorisation, a tenth of the whole modular factorisation, which is
    computed for the chosen prime only)."""
    lc = dup_LC(f, ZZ)
    best, fewest = 0, 0
    tried = 0
    for p in _primes():
        if lc % p == 0:
            continue
        F = FiniteField(p)
        fp = dup_convert(f, ZZ, F)
        if dup_degree(fp) != dup_degree(f):
            continue
        if dup_degree(dup_gcd(fp, dup_diff(fp, 1, F), F)) > 0:
            continue
        count = sum(dup_degree(g)//d for g, d in gf_ddf(dup_monic(fp, F), F))
        if not best or count < fewest:
            best, fewest = p, count
        tried += 1
        if tried >= _PRIMES_TRIED or fewest == 1:
            break
    if not best:
        raise ValueError('no suitable prime found for %s' % (f,))
    F = FiniteField(best)
    _, factors = gf_factor_sqf(dup_convert(f, ZZ, F), F)
    return best, [dup_convert(g, F, ZZ) for g in factors]


def dup_zz_cyclotomic_poly(n: int) -> list[int]:
    """The ``n``-th cyclotomic polynomial: ``x**n - 1`` divided by the
    cyclotomic polynomials of the proper divisors of ``n``."""
    if n < 1:
        raise ValueError('the index of a cyclotomic polynomial must be positive, got %d' % n)
    result = [1] + [0]*(n - 1) + [-1]
    for d in range(1, n):
        if n % d == 0:
            result = dup_div(result, dup_zz_cyclotomic_poly(d), ZZ)[0]
    return result


def dup_zz_cyclotomic_factor(f: list[int]) -> Optional[list[list[int]]]:
    """The irreducible factors of ``x**n - 1`` (the cyclotomic
    polynomials of the divisors of ``n``) and of ``x**n + 1`` (those of
    the divisors of ``2 n`` which do not divide ``n``); ``None`` when
    ``f`` has another shape."""
    n = dup_degree(f)
    if n < 1 or f[0] != 1 or any(f[1:-1]) or f[-1] not in (1, -1):
        return None
    if f[-1] == -1:
        divisors = [d for d in range(1, n + 1) if n % d == 0]
    else:
        divisors = [d for d in range(1, 2*n + 1) if (2*n) % d == 0 and n % d != 0]
    return sorted((dup_zz_cyclotomic_poly(d) for d in divisors), key=lambda g: (len(g), g))


def dup_zz_zassenhaus(f: list[int]) -> list[list[int]]:
    """The irreducible factors (primitive, positive leading coefficient)
    of a primitive square-free ``f`` with positive leading coefficient,
    sorted."""
    n = dup_degree(f)
    if n <= 1:
        return [list(f)]
    cyclotomic = dup_zz_cyclotomic_factor(f)
    if cyclotomic is not None:
        return cyclotomic
    p, modular = _good_prime(f)
    if len(modular) == 1:
        return [list(f)]
    if len(modular) >= _KNAPSACK_THRESHOLD:
        return _knapsack_recombination(f, p, modular)
    bound = dup_zz_mignotte_bound(f, ZZ)
    lifted, m = dup_zz_hensel_lift(p, f, modular, 2*bound + 1)
    return _subset_recombination(f, lifted, m)


def _subset_recombination(f: list[int], lifted: list[list[int]], m: int) -> list[list[int]]:
    """The irreducible factors of ``f`` from its monic factors modulo
    ``m`` (above twice the Mignotte bound): trial division by the
    products over the subsets of increasing size."""
    remaining = list(lifted)
    factors: list[list[int]] = []
    current = list(f)
    size = 1
    while 2*size <= len(remaining):
        found = False
        for subset in combinations(range(len(remaining)), size):
            candidate = _candidate_factor(current, [remaining[i] for i in subset], m)
            quotient = _zz_trial_division(current, candidate) if _divides_leading(current, candidate) else None
            if quotient is not None:
                factors.append(candidate)
                current = quotient
                remaining = [g for i, g in enumerate(remaining) if i not in subset]
                found = True
                break
        if not found:
            size += 1
    if dup_degree(current) > 0:
        factors.append(current)
    factors.sort(key=lambda g: (len(g), g))
    return factors


def _candidate_factor(f: list[int], modular: list[list[int]], m: int) -> list[int]:
    """The primitive part, with positive leading coefficient, of ``lc(f)``
    times the product of the monic factors modulo ``m`` (symmetric
    residues): the factor of ``f`` they lift, if they lift one."""
    candidate = [dup_LC(f, ZZ) % m]
    for g in modular:
        candidate = dup_trunc(dup_mul(candidate, g, ZZ), m, ZZ)
    _, candidate = dup_primitive(candidate, ZZ)
    if dup_LC(candidate, ZZ) < 0:
        candidate = [-c for c in candidate]
    return candidate


# ---------------------------------------------------------------------------
# van Hoeij's recombination

def _dup_div_monic_mod(f: list[int], g: list[int], m: int) -> tuple[list[int], list[int]]:
    """The quotient and the remainder of ``f`` by the monic ``g`` modulo
    ``m``, coefficients in ``[0, m)`` (not stripped): those of the exact
    division over ``ZZ`` reduced modulo ``m``, since dividing by a monic
    polynomial only multiplies and subtracts. Each coefficient is reduced
    before it is used, so that the numbers stay below ``|f| + deg(g) m
    |g|`` (the exact quotient over ``ZZ`` grows like ``|g|**deg(f)``)."""
    df, dg = len(f) - 1, len(g) - 1
    if df < dg:
        return [], [c % m for c in f]
    remainder = list(f)
    quotient = [0]*(df - dg + 1)
    tail = g[1:]
    for i in range(df - dg + 1):
        c = remainder[i] % m
        quotient[i] = c
        if c:
            for j, b in enumerate(tail, i + 1):
                remainder[j] -= c*b
    return quotient, [c % m for c in remainder[df - dg + 1:]]


def _cld_bounds(f: list[int]) -> list[int]:
    r"""Bounds ``B_j`` on the coefficient of ``x**j`` (``j = 0, ...,
    n - 1``) of ``f g'/g``, for every factor ``g`` of ``f`` in ``ZZ[x]``
    (in fact over ``CC``).

    ``f g'/g`` is the sum over the roots ``alpha`` of ``g`` of
    ``f/(x - alpha)``, whose coefficient of ``x**j`` is ``sum_{i > j} a_i
    alpha**(i - j - 1)`` and, as ``f(alpha) = 0``, also ``-sum_{i <= j}
    a_i alpha**(i - j - 1)``. For any ``r > 0`` the first sum is at most
    ``top_j(r) = sum_{i > j} |a_i| r**(i - j - 1)`` when ``|alpha| <= r``
    and the second at most ``bottom_j(r) = sum_{i <= j} |a_i| r**(i - j -
    1)`` when ``|alpha| >= r``, hence ``B_j = n min_r max(top_j(r),
    bottom_j(r))`` (the bound of Hart, van Hoeij and Novocin, see
    :func:`dup_zz_van_hoeij`). The radii tried are powers of two near
    the moduli of the roots read from the Newton polygon (any radius gives
    a valid bound; the good ones a small one); ``top`` and ``bottom`` are
    computed by Horner-like recurrences, rounded up."""
    n = dup_degree(f)
    a = [abs(c) for c in reversed(f)]
    # the upper hull of the points (i, log|a_i|): its slopes are minus the
    # logarithms of the moduli of the roots
    points = [(i, a[i].bit_length()) for i in range(n + 1) if a[i]]
    hull: list[tuple[int, int]] = []
    for point in points:
        while len(hull) >= 2:
            (i1, l1), (i2, l2) = hull[-2], hull[-1]
            # drop the middle point when it lies below the chord
            if (l2 - l1)*(point[0] - i1) <= (point[1] - l1)*(i2 - i1):
                hull.pop()
            else:
                break
        hull.append(point)
    exponents = {0}
    for (i1, l1), (i2, l2) in zip(hull, hull[1:]):
        centre = -((l2 - l1)//(i2 - i1))
        exponents.update(range(centre - 3, centre + 4))
    best: list[int] = [0]*n
    for e in sorted(exponents):
        top = [0]*n
        t = a[n]
        top[n - 1] = t
        for j in range(n - 1, 0, -1):
            # top_{j-1} = a_j + r top_j
            t = a[j] + (t << e if e >= 0 else -((-t) >> -e))
            top[j - 1] = t
        b = 0
        for j in range(n):
            # bottom_j = (a_j + bottom_{j-1})/r, rounded up
            s = a[j] + b
            b = -((-s) >> e) if e >= 0 else s << -e
            value = top[j] if top[j] >= b else b
            if not best[j] or value < best[j]:
                best[j] = value
    return [n*v for v in best]


def _logarithmic_derivatives(f: list[int], lifted: list[list[int]], m: int) -> list[list[int]]:
    """For each monic factor ``g`` of ``f`` modulo ``m``, the coefficients
    of ``(f quo g) g'`` modulo ``m`` (symmetric residues), that of
    ``x**j`` at index ``j``: additive over products of the factors, and
    for the modular image of a factor ``G`` of ``f`` in ``ZZ[x]`` equal
    to ``f G'/G`` (an integer polynomial) modulo ``m``."""
    n = dup_degree(f)
    data: list[list[int]] = []
    half = m//2
    for g in lifted:
        quotient, _ = _dup_div_monic_mod(f, g, m)
        derivative = dup_diff(g, 1, ZZ)
        product = [0]*(len(quotient) + len(derivative) - 1) if derivative else []
        for i, c in enumerate(quotient):
            if c:
                for k, d in enumerate(derivative, i):
                    product[k] += c*d
        row = [0]*n
        for k, c in enumerate(reversed(product)):
            c %= m
            row[k] = c - m if c > half else c
        data.append(row)
    return data


def _column_partition(basis: list[list[int]]) -> Optional[list[list[int]]]:
    """The partition of the modular factors which the rows of a lattice
    basis describe, or ``None``: the indices grouped by equal columns,
    when there are no more groups than rows. Every row is then a
    combination of the 0-1 indicator vectors of the groups, and for
    independent rows these span the same rational space as the rows
    (equivalently: the reduced echelon form of the rows consists of these
    indicator vectors); with more groups than rows that cannot be."""
    groups: dict[tuple[int, ...], list[int]] = {}
    width = len(basis[0])
    for i in range(width):
        groups.setdefault(tuple(row[i] for row in basis), []).append(i)
    if len(groups) > len(basis):
        return None
    return sorted(groups.values())


def _scaled_column(column: list[int], m: int, bits: int) -> list[int]:
    """The nearest integers ``y_i`` to ``2**bits c_i/m``."""
    twice = 2*m
    return [((c << (bits + 1)) + m)//twice for c in column]


def _knapsack_start(basis: list[list[int]], column: list[int], m: int, bits: int) -> list[list[int]]:
    """The first reduction of van Hoeij's lattice with ``bits`` bits of a
    coefficient of the logarithmic derivatives.

    ``basis`` spans a lattice ``L`` of ``ZZ**r`` containing the 0-1
    vectors ``v`` of the irreducible factors; ``column`` holds the
    residues ``c_i`` modulo ``m`` of one coefficient, with ``2**bits B <=
    m`` for its bound ``B``. With ``y_i`` the nearest integer to ``2**bits
    c_i/m``, the vector ``(v, v.y - k 2**bits)`` lies, for some integer
    ``k``, in the lattice ``Lambda`` spanned by the rows ``(w, w.y mod
    2**bits)`` (``w`` in the basis) and ``(0, 2**bits)``, and has the
    squared length at most ``r + (1 + r/2)**2`` (``v.y`` differs from
    ``2**bits/m`` times the true coefficient of the factor by at most
    ``r/2``, and that is at most ``1`` in absolute value). After an LLL
    reduction, the basis vectors up to the last Gram–Schmidt vector within
    that bound span every such vector: they are returned (rows of length
    ``r + 1``; their projections span the new ``L``)."""
    r = len(basis[0])
    modulus = 1 << bits
    half = modulus >> 1
    y = _scaled_column(column, m, bits)
    rows: list[list[int]] = []
    for w in basis:
        z = 0
        for a, c in zip(w, y):
            if a:
                z += a*c
        z %= modulus
        rows.append(w + [z - modulus if z > half else z])
    rows.append([0]*r + [modulus])
    return lll_reduction(rows).short_part(_knapsack_bound(r))


def _knapsack_refine(lattice: list[list[int]], column: list[int], m: int, bits: int, more: int) -> list[list[int]]:
    """The reduction of :func:`_knapsack_start` continued with ``more >
    bits`` bits of the same coefficient (gradual feeding).

    With ``y'`` the column at ``more`` bits and ``delta = y' - 2**s y``,
    ``s = more - bits``, the map ``(w, z) -> (w, 2**s z + w.delta)`` is an
    isomorphism from the lattice of ``bits`` bits onto that of ``more``
    bits (it maps ``(0, 2**bits)`` to ``(0, 2**more)`` and ``z = w.y mod
    2**bits`` to ``w.y' mod 2**more``), which maps the short vector of a
    factor to that of the factor: the images of the rows ``lattice``
    returned by the previous reduction span the vectors of the factors.
    Their last coordinates are only ``s`` bits longer than those the
    reduction made small, so that the new reduction only has the new bits
    to absorb, and the lattice keeps its rank but for the vectors now too
    long."""
    r = len(lattice[0]) - 1
    s = more - bits
    y = _scaled_column(column, m, bits)
    delta = [b - (a << s) for a, b in zip(y, _scaled_column(column, m, more))]
    rows: list[list[int]] = []
    for row in lattice:
        z = row[r] << s
        for a, c in zip(row, delta):
            if a:
                z += a*c
        rows.append(row[:r] + [z])
    return lll_reduction(rows).short_part(_knapsack_bound(r))


def _knapsack_bound(r: int) -> Fraction:
    """``r + (1 + r/2)**2``: the squared length of the vectors of the
    factors in the lattices of :func:`_knapsack_start`."""
    return Fraction(4*r + (r + 2)**2, 4)


def _knapsack_factors(f: list[int], lifted: list[list[int]], m: int, basis: list[list[int]],
                      failed: set[tuple[int, ...]]) -> Optional[list[list[int]]]:
    """The irreducible factors of ``f`` when the lattice ``L`` spanned by
    the nonzero rows ``basis`` proves them, ``None`` otherwise.

    ``L`` contains the 0-1 vectors of the irreducible factors. One row:
    they are all multiples of it, so there is one, ``f``. Otherwise, when
    the columns fall into groups (:func:`_column_partition`), every row is
    constant on each group, so is every vector of ``L``: the 0-1 vector of
    an irreducible factor is a union of groups. When each group gives a
    factor of ``f`` by trial division (its modular factors are those of a
    rational factor, the lifting being above twice the Mignotte bound),
    each group is in turn a union of the sets of the irreducible factors,
    so the groups are exactly these sets: the factors are proved
    irreducible, whether the rows are independent or not. The groups
    which failed are remembered in ``failed``."""
    if len(basis) == 1:
        return [list(f)]
    if not basis:
        raise ArithmeticError('the knapsack lattice lost the vector of f')
    partition = _column_partition(basis)
    if partition is None:
        return None
    factors: list[list[int]] = []
    for subset in partition:
        key = tuple(subset)
        if key in failed:
            return None
        candidate = _candidate_factor(f, [lifted[i] for i in subset], m)
        if not _divides_leading(f, candidate) or _zz_trial_division(f, candidate) is None:
            failed.add(key)
            return None
        factors.append(candidate)
    factors.sort(key=lambda g: (len(g), g))
    return factors


def _knapsack_recombination(f: list[int], p: int, modular: list[list[int]]) -> list[list[int]]:
    """The irreducible factors of the primitive square-free ``f`` from its
    monic irreducible factors modulo ``p``, by van Hoeij's algorithm with
    the logarithmic derivatives and gradual feeding (see
    :func:`dup_zz_van_hoeij`)."""
    n = dup_degree(f)
    r = len(modular)
    bounds = _cld_bounds(f)
    lifted, m = dup_zz_hensel_lift(p, f, modular, 2*dup_zz_mignotte_bound(f, ZZ) + 1)
    basis: list[list[int]] = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    failed: set[tuple[int, ...]] = set()
    step = max(r, _KNAPSACK_MIN_BITS)
    for lifts in range(_KNAPSACK_LIFTS + 1):
        if lifts:
            lifted, m = dup_zz_hensel_lift(p, f, modular, m*m)
        data = _logarithmic_derivatives(f, lifted, m)
        # the bits of each coefficient above its bound: 2**k B_j <= m
        known = [(m//bounds[j]).bit_length() - 1 for j in range(n)]
        order = [j for j in sorted(range(n), key=lambda j: (-known[j], j)) if known[j] > 0]
        # first each coefficient while it pays (see _column_exhausted), then
        # every bit of every coefficient
        for thorough in (False, True):
            for j in order:
                column = [data[i][j] for i in range(r)]
                bits = min(step, known[j])
                rank = len(basis)
                lattice = _knapsack_start(basis, column, m, bits)
                progressed = False
                while True:
                    projections = [row[:r] for row in lattice if any(row[:r])]
                    factors = _knapsack_factors(f, lifted, m, projections, failed)
                    if factors is not None:
                        return factors
                    if len(lattice) < rank:
                        progressed = True
                    elif not thorough and _column_exhausted(progressed, bits, len(lattice), r, step):
                        break
                    if bits == known[j]:
                        break
                    more = min(bits + step, known[j])
                    rank = len(lattice)
                    lattice = _knapsack_refine(lattice, column, m, bits, more)
                    bits = more
                # the next coefficient starts from a basis of the projections
                basis = lll_reduction(projections).basis
    return _subset_recombination(f, lifted, m)


def _column_exhausted(progressed: bool, bits: int, rank: int, r: int, step: int) -> bool:
    """Whether to leave a coefficient after ``bits`` of it have not lowered
    the rank ``rank`` of the lattice (a heuristic: the factors found are
    proved whatever data are fed). After a reduction which lowered the
    rank, the next one which does not shows that the coefficient is spent
    (the logarithmic derivatives of the conjugate modular factors are often
    related: of an even ``f``, for instance, that of ``g(-x)`` is ``+-``
    that of ``g(x)`` coefficient by coefficient; the leading coefficient,
    ``lc(f) deg g``, says nothing at all). Before, the coefficient is given
    the bits which a random one would need to remove a vector: the
    determinant of the lattice, ``2**bits`` times that of ``L``, must pass
    the bound ``(r/2)**(rank + 1)`` on the product of the Gram–Schmidt
    lengths, so about ``(rank + 1) log2(r)`` bits, plus one step."""
    if progressed:
        return True
    return bits >= (rank + 1)*(r.bit_length() + 1) + step


def dup_zz_van_hoeij(f: list[int]) -> list[list[int]]:
    r"""The irreducible factors (primitive, positive leading coefficient,
    sorted) of a primitive square-free ``f`` with positive leading
    coefficient, by van Hoeij's knapsack algorithm.

    Explanation
    ===========

    Zassenhaus' algorithm tries the subsets of the $r$ modular factors:
    $2^{r-1}$ trial divisions for an irreducible polynomial which splits
    modulo every prime (the Swinnerton-Dyer polynomials, the minimal
    polynomials of sums of square roots, of degree $2^k$ with $r =
    2^{k-1}$). Van Hoeij replaces the search by a lattice reduction.

    Let $f \equiv l\, g_1 \cdots g_r \pmod{m}$, $m = p^a$, $g_i$ monic,
    and let the *logarithmic derivative* of $g_i$ be $D_i = (f \operatorname{quo}
    g_i)\, g_i' \bmod m$, a polynomial of degree $n - 1$ (Belabas, van
    Hoeij, Klüners, Steel). For a factor $G \in \mathbb{Z}[x]$ of $f$ with
    $G \equiv \operatorname{lc}(G) \prod g_i^{v_i}$, $v \in \{0, 1\}^r$,
    $\sum_i v_i D_i \equiv f G'/G \pmod m$, and $f G'/G = \sum_{G(\alpha)
    = 0} f/(x - \alpha)$ is an integer polynomial whose coefficient of
    $x^j$ is at most $B_j = n \min_{\rho > 0} \max(\sum_{i > j} |a_i|
    \rho^{i-j-1}, \sum_{i \le j} |a_i| \rho^{i-j-1})$ in absolute value
    (:func:`_cld_bounds`): unlike the power sums of the roots, these
    bounds do not grow with the leading coefficient, and the coefficients
    at both ends of $f G'/G$ have the smallest ones. So for every $j$,
    $\sum v_i D_{ij}$ is congruent modulo $m$ to an integer below $B_j$:
    with $y_i$ the nearest integer to $2^k D_{ij}/m$ and $2^k B_j \le m$,
    $|\sum v_i y_i - c\, 2^k| \le 1 + r/2$ for some integer $c$, and $(v,
    \sum v_i y_i - c\, 2^k)$ is a vector of squared length at most $r + (1
    + r/2)^2$ of the lattice spanned by the rows $(w, w \cdot y)$, $w$ in
    a basis of a lattice $L \subset \mathbb{Z}^r$ which contains the 0-1
    vectors of the irreducible factors, and $(0, 2^k)$.

    After an LLL reduction, every vector of that length lies in the span of
    the first $t$ basis vectors, $t$ the last index with a Gram–Schmidt
    vector within the bound (exact Gram determinants: this is a proof, not
    an estimate). Their projections span the next $L$, still containing
    the 0-1 vectors of the irreducible factors. When $L$ has rank one,
    $f$ is irreducible; when the columns of its basis fall into no more
    classes of equal columns than it has rows, the classes are a
    partition of the modular factors whose products are checked by trial
    division, which proves the factorisation (:func:`_knapsack_factors`).
    The bits of a coefficient are fed gradually (Hart, van Hoeij,
    Novocin): $k$ grows by $\max(r, 16)$ bits at a time and the reduced
    vectors of the previous lattice are mapped to the new one (the
    isomorphism of :func:`_knapsack_refine`), so that each reduction only
    has the new bits to absorb. The coefficients are taken in the order of
    their known bits $\log_2(m/B_j)$, each left when a reduction stops
    lowering the rank after one did, or after the bits a random one would
    need (:func:`_column_exhausted`: the logarithmic derivatives of
    conjugate factors are often related, and the leading coefficient
    $\operatorname{lc}(f) \deg g_i$ says nothing); then every bit of every
    coefficient is used, then the lifting is squared (and, should four
    liftings not do, the subset search finishes). Which data are fed and
    when only bears on the speed: the factors found are proved.

    The lifting goes up to twice the Mignotte bound as for the subset
    search, which the trial divisions need; with $m$ that large each
    coefficient carries hundreds of bits, a few of which usually suffice.

    Examples
    ========

    >>> from sympy_extras.polys.factortools import dup_zz_van_hoeij
    >>> dup_zz_van_hoeij([1, 0, -10, 0, 1])
    [[1, 0, -10, 0, 1]]
    >>> dup_zz_van_hoeij([1, 0, -17, 0, 66, 0, -72])
    [[1, 0, -12], [1, 0, -3], [1, 0, -2]]

    References
    ==========

    .. [1] M. van Hoeij, *Factoring polynomials and the knapsack
           problem*, Journal of Number Theory 95 (2002), 167-189.
    .. [2] K. Belabas, M. van Hoeij, J. Klüners, A. Steel, *Factoring
           polynomials over global fields*, Journal de Théorie des Nombres
           de Bordeaux 21 (2009), 15-39 (the logarithmic derivatives).
    .. [3] W. Hart, M. van Hoeij, A. Novocin, *Practical polynomial
           factoring in polynomial time*, ISSAC 2011, 163-170 (the bounds,
           the coefficients at both ends, gradual feeding).
    .. [4] M. van Hoeij, A. Novocin, *Gradual sub-lattice reduction and
           a new complexity for factoring polynomials*, Algorithmica 63
           (2012), 616-633.
    """
    if dup_degree(f) <= 1:
        return [list(f)]
    p, modular = _good_prime(f)
    if len(modular) == 1:
        return [list(f)]
    return _knapsack_recombination(f, p, modular)


def _zz_trial_division(f: list[int], g: list[int]) -> Optional[list[int]]:
    """The quotient ``f/g`` over ``ZZ`` when ``g`` divides ``f`` exactly,
    ``None`` otherwise (the division stops at the first coefficient which
    is not divisible)."""
    df, dg = dup_degree(f), dup_degree(g)
    if df < dg:
        return None
    lc = g[0]
    remainder = list(f)
    quotient: list[int] = [0]*(df - dg + 1)
    for i in range(df - dg + 1):
        c = remainder[i]
        if c % lc:
            return None
        q = c//lc
        quotient[i] = q
        if q:
            for j in range(1, dg + 1):
                remainder[i + j] -= q*g[j]
    if any(remainder[df - dg + 1:]):
        return None
    return quotient


def _divides_leading(f: list[int], g: list[int]) -> bool:
    """Whether a trial division of ``f`` by ``g`` can succeed: the degrees
    and the leading and trailing coefficients allow it."""
    if not g or dup_degree(g) > dup_degree(f):
        return False
    if dup_LC(f, ZZ) % dup_LC(g, ZZ):
        return False
    tf, tg = f[-1], g[-1]
    if tg and tf % tg:
        return False
    return True


def dup_zz_factor_sqf(f: list[int], K: IntegerRing) -> tuple[int, list[list[int]]]:
    """The content (with the sign) and the irreducible factors of a
    square-free ``f``."""
    content, part = dup_decompose_content(f, K)
    if dup_degree(part) <= 0:
        return content, []
    return content, dup_zz_zassenhaus(part)


def dup_zz_factor(f: list[int], K: IntegerRing) -> tuple[int, list[tuple[list[int], int]]]:
    """The content (with the sign of the leading coefficient) and the
    irreducible factors with their multiplicities, primitive with
    positive leading coefficients, sorted by degree then
    lexicographically."""
    if not f:
        return 0, []
    content, sqf = dup_sqf_list(f, K)
    factors: list[tuple[list[int], int]] = []
    for g, k in sqf:
        # a power of x comes out of the trailing zeros
        zeros = 0
        while g and g[-1] == 0:
            g = g[:-1]
            zeros += 1
        if zeros:
            factors.append(([1, 0], k*zeros))
        unit, irreducibles = dup_zz_factor_sqf(g, K)
        if unit < 0:
            content = -content
        for h in irreducibles:
            factors.append((h, k))
    factors.sort(key=lambda item: (len(item[0]), item[0], item[1]))
    return content, factors


def dup_qq_factor(f: list[Fraction], K: RationalField) -> tuple[Fraction, list[tuple[list[Fraction], int]]]:
    """The constant and the irreducible factors (primitive with integer
    coefficients, positive leading coefficients) with their
    multiplicities."""
    if not f:
        return Fraction(0), []
    common, cleared = dup_clear_denoms(f, K)
    content, factors = dup_zz_factor([c.numerator for c in cleared], ZZ)
    return Fraction(content, common), [([Fraction(c) for c in g], k) for g, k in factors]


def dup_zz_irreducible_p(f: list[int], K: IntegerRing) -> bool:
    """Whether ``f`` is irreducible over ``ZZ`` (a primitive polynomial of
    positive degree with one factor of multiplicity one)."""
    if dup_degree(f) <= 0:
        return False
    content, factors = dup_zz_factor(f, K)
    return abs(content) == 1 and len(factors) == 1 and factors[0][1] == 1



# ---------------------------------------------------------------------------
# number fields: Trager's algorithm


def dup_ext_norm(f: list[list[Fraction]], K: AlgebraicField) -> list[Fraction]:
    """The norm ``N(f)`` of a polynomial over ``QQ(alpha)``: the resultant
    in ``alpha`` of the minimal polynomial and ``f`` (a polynomial in
    ``x`` with rational coefficients, the product of the conjugates of
    ``f``), interpolated from the norms of its values at integers
    (:func:`~sympy_extras.polys.numberfields.norms.dup_norm`)."""
    from .numberfields.norms import dup_norm
    return dup_norm(f, K)


def dup_ext_sqf_norm(f: list[list[Fraction]], K: AlgebraicField) -> tuple[int, list[list[Fraction]], list[Fraction]]:
    """``(s, g, N)`` with ``g = f(x - s alpha)`` and ``N = N(g)``
    square-free (the shifts ``s = 0, 1, -1, 2, ...`` are tried in turn;
    finitely many fail for a square-free ``f``)."""
    s = 0
    while True:
        shift = K.mul(K.from_int(-s), K.alpha)
        g = dup_shift(f, shift, K) if s else list(f)
        norm = dup_ext_norm(g, K)
        if _qq_sqf_p(norm):
            return s, g, norm
        s = -s if s > 0 else 1 - s


def _qq_sqf_p(f: list[Fraction]) -> bool:
    """Whether ``f`` over ``QQ`` is square-free, through the integers:
    the gcd of ``F`` and ``F'``, ``F`` the polynomial with the
    denominators cleared, has the degree of the rational gcd, and the
    modular gcd over ``ZZ`` avoids the growth of the rational Euclidean
    remainders (the norms of degree 144 of the residues of a curve)."""
    if not f:
        return False
    _, cleared = dup_clear_denoms(f, QQ)
    return dup_sqf_p([c.numerator for c in cleared], ZZ)


def dup_ext_factor(f: list[list[Fraction]], K: AlgebraicField) -> tuple[list[Fraction], list[tuple[list[list[Fraction]], int]]]:
    """The leading coefficient and the monic irreducible factors over
    ``QQ(alpha)`` with their multiplicities (Trager: a shift making the
    norm square-free, the norm factored over ``QQ``, and each factor of
    the norm gives the factor ``gcd(g, N_i)`` over the field)."""
    if not f:
        return [], []
    lc = dup_LC(f, K)
    f = dup_monic(f, K)
    _, sqf = dup_sqf_list(f, K)
    factors: list[tuple[list[list[Fraction]], int]] = []
    for g, k in sqf:
        if dup_degree(g) == 1:
            factors.append((g, k))
            continue
        s, shifted, norm = dup_ext_sqf_norm(g, K)
        _, norm_factors = dup_qq_factor(norm, QQ)
        back = K.mul(K.from_int(s), K.alpha)
        for h, _ in norm_factors:
            over_field: list[list[Fraction]] = [K.from_rational(c) for c in h]
            factor = dup_gcd(shifted, over_field, K)
            if dup_degree(factor) > 0:
                factors.append((dup_shift(factor, back, K) if s else factor, k))
    factors.sort(key=lambda item: (len(item[0]), item[1]))
    return lc, factors

