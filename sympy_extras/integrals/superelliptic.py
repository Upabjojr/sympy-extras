r"""A proved bound on the torsion of the Jacobian of a superelliptic curve
`y^n = P(x)` over a number field, by its reductions modulo primes: the
torsion test of Trager's algorithm on the curves of
:mod:`sympy_extras.integrals.trager` with a root of index `n`.

Let `C` be the smooth projective curve of `y^n = P(x)`, `P` squarefree of
degree `d` with rational coefficients, of genus

.. math:: g = \frac{(n - 1)(d - 1) + 1 - \gcd(n, d)}{2}

(Riemann–Hurwitz for the cyclic cover `(x, y) \mapsto x` of the line,
totally ramified above the roots of `P`, with `\gcd(n, d)` places above
infinity), and `K` a number field. For a prime `p` with `p \nmid n`, the
coefficients of `P` integral at `p` and `P \bmod p` squarefree of degree
`d`, the branch points of the cover stay distinct modulo `p`, so `C` and
its Jacobian `J` have good reduction at every prime `\mathfrak p` of `K`
above `p` (a tamely ramified cyclic cover of the line whose branch
locus does not collide modulo `p` extends to a smooth cover).

**Reduction.** For a prime `\mathfrak p` of good reduction with residue
field `\mathbb F_q`, the reduction `J(K) \to J(\mathbb F_q)` is a group
homomorphism injective on the torsion of order prime to `p` (the kernel
of the reduction is the group of points of a formal group, which has no
torsion prime to `p`: [Katz]_, appendix; [Silverman]_, VII.3.1 for
elliptic curves). So a point of `J(K)` of finite order `m` has `m =
p^v m'` with `m' \mid \# J(\mathbb F_q)`. With two primes `p_1 \ne p_2`
(or more) this bounds `m` completely: `v_{p_i}(m) \le v_{p_i}(\#
J_j)` for every `j \ne i`, so `m` divides

.. math:: M = \gcd_i \left(p_i^{e_i}\, \# J(\mathbb F_{q_i})\right),
          \qquad e_i = \min_{j \ne i} v_{p_i}(\# J(\mathbb F_{q_j})),

and a divisor class `D` is torsion if and only if `M D` is principal
(Trager's thesis, chapter 6, uses the same reduction to decide the
torsion of the residue divisor).

**The order of** `J(\mathbb F_q)`. The number `N_i` of points of `C` over
`\mathbb F_{p^i}` is that of the affine curve (smooth: `P \bmod p` is
squarefree), `\sum_x \#\{y : y^n = P(x)\}` with `\#\{y : y^n = c\} =
\gcd(n, p^i - 1)` for a nonzero `c` which is a `\gcd(n, p^i - 1)`-th
power and 0 otherwise, plus the places above infinity, one for each
root `w` of `w^{\gcd(n, d)} = \operatorname{lc}(P)` in the field (the
function `y^{n/\gcd(n, d)}/x^{d/\gcd(n, d)}` takes the value `w` there,
and each place is totally ramified over infinity with residue field
`\mathbb F_{p^i}(w)`). By the Weil conjectures for curves the zeta
function of `C` is `L(T)/((1 - T)(1 - pT))` with `L(T) = \prod_{j=1}^{2g}
(1 - \alpha_j T)`, `N_i = p^i + 1 - \sum_j \alpha_j^i`; the power sums
`i = 1, \ldots, g` give the first `g` coefficients of `L` by Newton's
identities, the functional equation `c_{2g - k} = p^{g - k} c_k` the
others, and `\# J(\mathbb F_{p^f}) = \prod_j (1 - \alpha_j^f)` ([Weil]_;
[Stichtenoth]_, chapter 5). The residue degree `f` of a prime of `K`
above `p` is the smallest degree of an irreducible factor modulo `p` of
the minimal polynomial of an integral primitive element of `K`
(Dedekind–Kummer, for `p` not dividing its discriminant).

The points over `\mathbb F_{p^i}` are counted in the logarithms of a
primitive element (the products are sums of exponents, the sums go
through Zech's logarithms), which limits the count to fields of
:data:`FIELD_SIZE_LIMIT` elements: the genus times the logarithm of the
smallest good prime is bounded.

The module is original code; it imports no SymPy.

Examples
========

>>> from fractions import Fraction
>>> from sympy_extras.integrals.superelliptic import genus, point_counts, l_polynomial, jacobian_order
>>> P = [Fraction(1), Fraction(0), Fraction(0), Fraction(1)]       # x**3 + 1
>>> genus(3, 3), point_counts(P, 3, 7, 2)
(1, [9, 63])
>>> L = l_polynomial(P, 3, 7)
>>> L, jacobian_order(L, 7, 1), jacobian_order(L, 7, 2)
([1, 1, 7], 9, 63)

References
==========

.. [Katz] N. M. Katz, *Galois properties of torsion points on abelian
   varieties*, Inventiones Math. 62 (1981), 481-502 (appendix: the
   injectivity of the reduction on torsion).
.. [Silverman] J. H. Silverman, *The Arithmetic of Elliptic Curves*,
   2nd ed., Springer, 2009, Proposition VII.3.1.
.. [Weil] A. Weil, *Sur les courbes algébriques et les variétés qui
   s'en déduisent*, Hermann, 1948.
.. [Stichtenoth] H. Stichtenoth, *Algebraic Function Fields and Codes*,
   2nd ed., Springer, 2009, chapter 5 (the L-polynomial and the class
   number).
.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984, chapter 6.
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.ntheory.factor_ import divisors, factorint
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.polys.densearith import dup_rem, dup_sub
from sympy_extras.polys.densebasic import dup_degree, dup_strip
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.euclidtools import dup_gcd
from sympy_extras.polys.galoistools import gf_frobenius_map, gf_frobenius_monomial_base, gf_irreducible_p, gf_pow_mod

__all__ = ['genus', 'good_reduction', 'point_counts', 'l_polynomial', 'jacobian_order', 'integral_minimal_polynomial',
           'residue_degree', 'torsion_bound', 'torsion_orders']

#: the largest field `\mathbb F_{p^i}` whose points are counted (the
#: logarithm tables have this many entries)
FIELD_SIZE_LIMIT: Final[int] = 200000

#: the bound ``M`` above which further primes are taken to lower it
_SMALL_BOUND: Final[int] = 12

#: the most primes used for one bound
_MAX_PRIMES: Final[int] = 6

#: the most primes scanned for good reduction and small residue degrees
_SCANNED_PRIMES: Final[int] = 400


def genus(n: int, d: int) -> int:
    """The genus of the smooth projective curve ``y**n = P(x)`` with ``P``
    squarefree of degree ``d >= 1``.

    >>> from sympy_extras.integrals.superelliptic import genus
    >>> genus(2, 3), genus(2, 6), genus(3, 3), genus(3, 4), genus(4, 4), genus(5, 1)
    (1, 2, 1, 3, 3, 0)
    """
    return ((n - 1) * (d - 1) + 1 - math.gcd(n, d)) // 2


def _reduced(P: Sequence[Fraction], p: int) -> Optional[list[int]]:
    """``P`` modulo ``p`` (highest degree first), or ``None`` when a
    denominator is divisible by ``p``."""
    result: list[int] = []
    for c in P:
        if c.denominator % p == 0:
            return None
        result.append(c.numerator * pow(c.denominator, -1, p) % p)
    return result


def good_reduction(P: Sequence[Fraction], n: int, p: int) -> Optional[list[int]]:
    """``P`` modulo the prime ``p`` when the curve ``y**n = P`` has good
    reduction at ``p`` (``p`` does not divide ``n`` nor a denominator,
    ``P mod p`` keeps its degree and is squarefree), ``None`` otherwise.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import good_reduction
    >>> P = [Fraction(1), Fraction(0), Fraction(1), Fraction(1)]       # x**3 + x + 1, discriminant -31
    >>> good_reduction(P, 3, 5), good_reduction(P, 3, 31), good_reduction(P, 3, 3)
    ([1, 0, 1, 1], None, None)
    """
    if n % p == 0:
        return None
    reduced = _reduced(P, p)
    if reduced is None or reduced[0] == 0:
        return None
    K = FiniteField(p)
    derivative = dup_strip([c * (len(reduced) - 1 - i) % p for i, c in enumerate(reduced[:-1])], K)
    if dup_degree(reduced) >= 1 and dup_degree(dup_gcd(reduced, derivative, K)) > 0:
        return None
    return reduced


class _LogField:
    """The field `\\mathbb F_{p^i}` in the logarithms of a primitive
    element ``t`` (an element `t^k` is ``k``, zero is ``-1``): the
    element with the coordinates ``c_j`` in the powers of ``t`` (``t`` a
    root of the primitive polynomial ``modulus``) is coded by ``sum(c_j
    p**j)``, ``log`` maps a code to its logarithm and ``zech[k]`` is the
    logarithm of ``1 + t**k``."""

    def __init__(self, p: int, i: int) -> None:
        self.p: Final[int] = p
        self.size: Final[int] = p**i
        order = self.size - 1
        modulus = _primitive_polynomial(p, i)
        log = [-1] * self.size
        # t**k as coordinates, low degree first, multiplied by t each step
        coordinates = [0] * i
        coordinates[0] = 1
        powers = [0] * order
        for k in range(order):
            code = 0
            for c in reversed(coordinates):
                code = code * p + c
            powers[k] = code
            log[code] = k
            # times t, reduced by the monic modulus (low degree first: m_0 + ... + t**i)
            top = coordinates[-1]
            coordinates = [0] + coordinates[:-1]
            if top:
                coordinates = [(c - top * m) % p for c, m in zip(coordinates, modulus)]
        zech = [-1] * order
        for k in range(order):
            code = powers[k]
            # 1 + t**k: the constant coordinate (the lowest digit) plus one
            low = code % p
            one_more = code - low + (low + 1) % p
            zech[k] = log[one_more]
        self.log: Final[list[int]] = log
        self.zech: Final[list[int]] = zech

    def add(self, a: int, b: int) -> int:
        if a < 0:
            return b
        if b < 0:
            return a
        order = self.size - 1
        z = self.zech[(b - a) % order]
        if z < 0:
            return -1
        return (a + z) % order

    def mul(self, a: int, b: int) -> int:
        if a < 0 or b < 0:
            return -1
        return (a + b) % (self.size - 1)

    def from_int(self, c: int) -> int:
        """The logarithm of the element ``c`` of the prime field."""
        return self.log[c % self.p]


def _prime_divisors(m: int) -> list[int]:
    return [q for q in factorint(m) if q > 1]


def _primitive_polynomial(p: int, i: int) -> list[int]:
    """A monic polynomial of degree ``i`` over `\\mathbb F_p` whose root is a
    primitive element of `\\mathbb F_{p^i}`: the coefficients below the
    leading one, low degree first (for ``i = 1``, ``[-g]`` with ``g`` a
    primitive root)."""
    K = FiniteField(p)
    order = p**i - 1
    exponents = [order // q for q in _prime_divisors(order)]
    for code in range(1, p**i):
        # the candidates t**i + c_(i-1) t**(i-1) + ... + c_0, c_0 != 0
        low = [(code // p**j) % p for j in range(i)]
        if low[0] == 0:
            continue
        f = [1] + list(reversed(low))
        if not gf_irreducible_p(f, K):
            continue
        t = dup_rem([1, 0], f, K)
        if all(gf_pow_mod(t, e, f, K) != [1] for e in exponents):
            return low
    raise ValueError('no primitive polynomial')   # pragma: no cover (one always exists)


@functools.lru_cache(maxsize=64)
def _log_field(p: int, i: int) -> _LogField:
    return _LogField(p, i)


def point_counts(P: Sequence[Fraction], n: int, p: int, count: int) -> list[int]:
    """The numbers of points of the smooth projective curve ``y**n = P``
    over the fields of ``p**i`` elements, ``i = 1, ..., count``, for a
    prime ``p`` of good reduction (:func:`good_reduction`); ``ValueError``
    otherwise or when a field is larger than :data:`FIELD_SIZE_LIMIT`.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import point_counts
    >>> point_counts([Fraction(1), Fraction(0), Fraction(0), Fraction(1)], 2, 5, 2)    # y**2 = x**3 + 1
    [6, 36]
    """
    reduced = good_reduction(P, n, p)
    if reduced is None:
        raise ValueError('the curve has bad reduction at %d' % p)
    d = len(reduced) - 1
    g_infinity = math.gcd(n, d)
    counts: list[int] = []
    for i in range(1, count + 1):
        if p**i > FIELD_SIZE_LIMIT:
            raise ValueError('the field of %d**%d elements is too large' % (p, i))
        F = _log_field(p, i)
        order = F.size - 1
        h = math.gcd(n, order)
        coefficients = [F.from_int(c) for c in reduced]
        total = 0
        # x = 0
        value = coefficients[-1]
        total += 1 if value < 0 else (h if value % h == 0 else 0)
        for k in range(order):
            value = coefficients[0]
            for c in coefficients[1:]:
                value = F.add(F.mul(value, k), c)
            if value < 0:
                total += 1
            elif value % h == 0:
                total += h
        h_infinity = math.gcd(g_infinity, order)
        if coefficients[0] % h_infinity == 0:
            total += h_infinity
        counts.append(total)
    return counts


def l_polynomial(P: Sequence[Fraction], n: int, p: int) -> list[int]:
    """The coefficients ``c_0, ..., c_(2g)`` of the numerator ``L(T)`` of
    the zeta function of the curve ``y**n = P`` over `\\mathbb F_p` (a
    prime of good reduction), from the numbers of points over the fields
    of ``p**i`` elements, ``i <= g``, by Newton's identities and the
    functional equation; ``ValueError`` when the counts are not those of
    a curve of genus ``g`` (they always are at a prime of good reduction).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import l_polynomial
    >>> l_polynomial([Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)], 2, 7)
    [1, 0, 0, 0, 49]
    """
    d = len(P) - 1
    g = genus(n, d)
    counts = point_counts(P, n, p, g)
    # power sums of the reciprocal roots: s_i = p**i + 1 - N_i
    s = [p**i + 1 - N for i, N in enumerate(counts, start=1)]
    e = [1]
    for k in range(1, g + 1):
        total = sum((-1)**(i - 1) * e[k - i] * s[i - 1] for i in range(1, k + 1))
        if total % k:
            raise ValueError('the counts are not those of a curve of genus %d' % g)
        e.append(total // k)
    c = [(-1)**k * e[k] for k in range(g + 1)]
    c = c + [p**(g - k) * c[k] for k in range(g - 1, -1, -1)]
    return c


def jacobian_order(L: Sequence[int], p: int, f: int) -> int:
    """The order of the Jacobian over `\\mathbb F_{p^f}`, ``prod(1 -
    alpha**f)`` over the reciprocal roots ``alpha`` of ``L``, by their
    power sums.

    >>> from sympy_extras.integrals.superelliptic import jacobian_order
    >>> jacobian_order([1, 1, 7], 7, 1), jacobian_order([1, 1, 7], 7, 2)
    (9, 63)
    """
    two_g = len(L) - 1
    if two_g == 0:
        return 1
    # the elementary symmetric functions of the alpha: e_k = (-1)**k c_k
    e = [(-1)**k * L[k] for k in range(two_g + 1)]
    # power sums s_1, ..., s_(2g f) by Newton's identities
    s = [0]
    for k in range(1, two_g * f + 1):
        total = sum((-1)**(i - 1) * e[i] * s[k - i] for i in range(1, min(k - 1, two_g) + 1))
        if k <= two_g:
            total += (-1)**(k - 1) * k * e[k]
        s.append(total)
    # the elementary symmetric functions of the alpha**f from their power sums
    t = [s[k * f] for k in range(two_g + 1)]
    E = [1]
    for k in range(1, two_g + 1):
        total = sum((-1)**(i - 1) * E[k - i] * t[i] for i in range(1, k + 1))
        E.append(total // k)
    return sum((-1)**k * E[k] for k in range(two_g + 1))


def integral_minimal_polynomial(minpoly: Sequence[Fraction]) -> tuple[list[int], int]:
    """The minimal polynomial (monic, integral) of ``c*theta`` for ``theta``
    a root of the irreducible ``minpoly`` and ``c`` the least common
    multiple of the denominators of the monic ``minpoly``, and ``c``.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import integral_minimal_polynomial
    >>> integral_minimal_polynomial([Fraction(1), Fraction(0), Fraction(-1, 2)])
    ([1, 0, -2], 2)
    """
    lead = minpoly[0]
    monic = [a / lead for a in minpoly]
    c = math.lcm(*[a.denominator for a in monic])
    result: list[int] = []
    for i, a in enumerate(monic):
        value = a * c**i
        if value.denominator != 1:   # pragma: no cover (c clears every denominator)
            raise ValueError('not integral')
        result.append(value.numerator)
    return result, c


def residue_degree(minpoly: Optional[Sequence[Fraction]], p: int) -> Optional[int]:
    """The smallest residue degree of a prime above ``p`` of the number
    field of a root of the irreducible ``minpoly`` (one for the
    rationals, ``minpoly`` ``None`` or linear), or ``None`` when ``p`` divides the discriminant
    of its integral primitive element (Dedekind–Kummer does not apply).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import residue_degree
    >>> cyclotomic = [Fraction(1), Fraction(1), Fraction(1)]
    >>> residue_degree(cyclotomic, 5), residue_degree(cyclotomic, 7), residue_degree(cyclotomic, 3)
    (2, 1, None)
    """
    if minpoly is None or len(minpoly) <= 2:
        return 1
    m = [c % p for c in integral_minimal_polynomial(minpoly)[0]]
    K = FiniteField(p)
    derivative = dup_strip([c * (len(m) - 1 - i) % p for i, c in enumerate(m[:-1])], K)
    if dup_degree(dup_gcd(m, derivative, K)) > 0:
        return None
    base = gf_frobenius_monomial_base(m, K)
    x = dup_rem([1, 0], m, K)
    h = x
    for f in range(1, len(m)):
        h = gf_frobenius_map(h, m, base, K)
        if dup_degree(dup_gcd(m, dup_sub(h, x, K), K)) > 0:
            return f
    return None   # pragma: no cover (an irreducible factor has degree at most deg m)


def torsion_bound(P: Sequence[Fraction], n: int, minpoly: Optional[Sequence[Fraction]] = None) -> Optional[int]:
    """A multiple ``M`` of the order of every point of finite order of the
    Jacobian of ``y**n = P`` (rational coefficients, squarefree) over the
    number field of a root of ``minpoly`` (the rationals when ``None``),
    from the orders of the Jacobians of its reductions at two primes or
    more (see the module docstring); ``None`` when no bound is found
    within the limits (the points over the fields of
    :data:`FIELD_SIZE_LIMIT` elements at most).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import torsion_bound
    >>> torsion_bound([Fraction(1), Fraction(0), Fraction(0), Fraction(1)], 2)     # y**2 = x**3 + 1: Z/6
    6
    """
    d = len(P) - 1
    g = genus(n, d)
    if g == 0:
        return 1
    # the good primes of residue degree one first (the orders of the
    # Jacobians over the prime fields have fewer common factors than over
    # their extensions), then the others by their residue degrees
    primes: list[tuple[int, int]] = []
    others: list[tuple[int, int]] = []
    M: Optional[int] = None
    p = 2
    for _ in range(_SCANNED_PRIMES):
        p = nextprime(p)
        if p**g > FIELD_SIZE_LIMIT:
            break
        if good_reduction(P, n, p) is None:
            continue
        f = residue_degree(minpoly, p)
        if f is None:
            continue
        if f > 1:
            others.append((f, p))
            continue
        M = _with_prime(primes, P, n, p, f)
        if M is not None and (M <= _SMALL_BOUND or len(primes) >= _MAX_PRIMES):
            return M
    others.sort()
    for f, p in others:
        if len(primes) >= _MAX_PRIMES or (M is not None and M <= _SMALL_BOUND):
            break
        M = _with_prime(primes, P, n, p, f)
    return M


def _with_prime(primes: list[tuple[int, int]], P: Sequence[Fraction], n: int, p: int, f: int) -> Optional[int]:
    """The bound with the order of the Jacobian over the field of ``p**f``
    elements added to ``primes`` (``None`` with fewer than two primes)."""
    try:
        L = l_polynomial(P, n, p)
    except ValueError:   # pragma: no cover (the counts at a good prime are those of the curve)
        return _combined_bound(primes) if len(primes) >= 2 else None
    primes.append((p, jacobian_order(L, p, f)))
    return _combined_bound(primes) if len(primes) >= 2 else None


def _valuation(m: int, p: int) -> int:
    v = 0
    while m % p == 0:
        m //= p
        v += 1
    return v


def _combined_bound(primes: list[tuple[int, int]]) -> int:
    """``gcd_i(p_i**e_i * N_i)`` with ``e_i`` the least valuation at
    ``p_i`` of the other ``N_j``."""
    M = 0
    for i, (p, N) in enumerate(primes):
        e = min(_valuation(other, p) for j, (_, other) in enumerate(primes) if j != i)
        M = math.gcd(M, p**e * N)
    return M


def torsion_orders(bound: int) -> list[int]:
    """The possible orders of a torsion point under ``bound`` (its
    divisors, in increasing order).

    >>> from sympy_extras.integrals.superelliptic import torsion_orders
    >>> torsion_orders(12)
    [1, 2, 3, 4, 6, 12]
    """
    return divisors(bound)
