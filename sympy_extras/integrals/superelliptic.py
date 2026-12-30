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

**The characters.** For `p \equiv 1 \pmod n` the cover `y^n = P` is
Galois over `\mathbb F_p` with the group of the `n`-th roots of unity, and
`L(T)` is the product over the characters `\chi \ne 1` of
`\mathbb F_p^\times` of order dividing `n` of polynomials `L_\chi(T)` of
degree `D_\chi = d - 1 - [\chi^d = 1]` ([Weil]_; [Schmidt]_, chapter II;
[Wan]_): with `S_i(\chi) = \sum_{x \in \mathbb F_{p^i}} \chi(N(P(x)))`
(`N` the norm to `\mathbb F_p`) the power sums of the reciprocal roots
of `L_\chi` are `-S_i(\chi) - [\chi^d = 1]\, \chi(\operatorname{lc}
P)^i`. (The affine points over `\mathbb F_{p^i}` number `p^i + \sum_{\chi
\ne 1} S_i(\chi)`, those at infinity `\sum_{\chi^{\gcd(n, d)} = 1}
\chi(\operatorname{lc} P)^i`.) The reciprocal roots of `L_{\bar\chi}`
are the complex conjugates `p/\alpha` of those of `L_\chi`, so that the
coefficients satisfy `c_{D - k}(\bar\chi)\, c_D(\chi) = p^{D - k}
c_k(\chi)`: the counts over `\mathbb F_{p^i}` for `i \le \lceil D/2
\rceil` (Newton's identities give `c_0, \ldots, c_{\lceil D/2\rceil}`)
determine `c_D(\chi)`, then every coefficient
(:func:`character_l_polynomial`). For `n = 4` and `\deg P = 4` (genus
three) the points over `\mathbb F_p` suffice, where the plain count
needs `\mathbb F_{p^3}`; the primes of residue degree one of a field
containing the `n`-th roots of unity are all `\equiv 1 \pmod n`, so the
orders of the Jacobians over the residue fields are known for many more
of them. The coefficients, in `\mathbb{Z}[\zeta_n]`, are computed modulo
a prime `\ell \equiv 1 \pmod n` larger than twice the Weil bound on the
coefficients of `L` (a ring homomorphism; a division by an element whose
image is zero is avoided), and `L` is checked to have integer
coefficients within that bound which satisfy the functional equation.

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
.. [Schmidt] W. M. Schmidt, *Equations over Finite Fields: An Elementary
   Approach*, 2nd ed., Kendrick Press, 2004, chapter II (the
   L-functions of multiplicative character sums, their degrees).
.. [Wan] D. Wan, *Lectures on zeta functions over finite fields*, 2007,
   lecture 2 (the L-function of `\chi(f(x))` and its trivial factor
   when the order of `\chi` divides `\deg f`).
"""
from __future__ import annotations

import functools
import math
from fractions import Fraction
from typing import Final, Optional, Sequence

from sympy_extras.ntheory.factor_ import divisors, factorint
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.ntheory.primetest import isprime
from sympy_extras.polys.densearith import dup_rem, dup_sub
from sympy_extras.polys.densebasic import dup_degree, dup_strip
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.euclidtools import dup_gcd
from sympy_extras.polys.galoistools import gf_frobenius_map, gf_frobenius_monomial_base, gf_irreducible_p, gf_pow_mod

__all__ = ['genus', 'good_reduction', 'point_counts', 'l_polynomial', 'character_l_polynomial', 'counted_degree',
           'is_countable', 'jacobian_order', 'integral_minimal_polynomial', 'residue_degree', 'torsion_bound',
           'torsion_orders', 'ModularJacobian', 'DivisorClass']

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

    For ``p = 1 (mod n)``, when it needs smaller fields, the polynomial is
    that of :func:`character_l_polynomial` (the same polynomial: the
    counts give it whenever they are possible).
    """
    d = len(P) - 1
    g = genus(n, d)
    if p % n == 1 and n > 2 and _character_depth(n, d) < g:
        found = character_l_polynomial(P, n, p)
        if found is not None:
            return found
    return _l_polynomial_by_counts(P, n, p)


def _l_polynomial_by_counts(P: Sequence[Fraction], n: int, p: int) -> list[int]:
    """:func:`l_polynomial` from the numbers of points over the fields of
    ``p**i`` elements, ``i <= g``."""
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


def _character_degrees(n: int, d: int) -> list[int]:
    """The degrees ``D_j = d - 1 - [n | j*d]`` of the factors ``L_chi`` of
    the L-polynomial for the characters ``chi_j``, ``j = 1, ..., n - 1``
    (``chi_j**d`` trivial when ``n`` divides ``j*d``)."""
    return [d - 1 - (1 if (j * d) % n == 0 else 0) for j in range(1, n)]


def _character_depth(n: int, d: int) -> int:
    """The degree ``i`` of the largest field `\\mathbb F_{p^i}` whose
    points :func:`character_l_polynomial` counts first: the largest
    ``ceil(D_j/2)``."""
    return max((D + 1) // 2 for D in _character_degrees(n, d))


def counted_degree(n: int, d: int, p: int) -> int:
    """The degree ``i`` of the largest field `\\mathbb F_{p^i}` whose
    points are counted for the L-polynomial of ``y**n = P`` (``deg P =
    d``) at ``p``: the genus, or fewer by the characters when ``p = 1
    (mod n)`` (:func:`character_l_polynomial`).

    >>> from sympy_extras.integrals.superelliptic import counted_degree, genus
    >>> genus(4, 4), counted_degree(4, 4, 7), counted_degree(4, 4, 149)
    (3, 3, 1)
    >>> genus(5, 4), counted_degree(5, 4, 11)
    (6, 2)
    """
    g = genus(n, d)
    if p % n == 1 and n > 2:
        return min(g, _character_depth(n, d))
    return g


def is_countable(P: Sequence[Fraction], n: int, p: int) -> bool:
    """Whether the L-polynomial of ``y**n = P`` at the prime ``p`` is found
    within :data:`FIELD_SIZE_LIMIT` (:func:`counted_degree`).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import is_countable
    >>> P = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]       # x**4 + 1
    >>> is_countable(P, 4, 59), is_countable(P, 4, 149)
    (False, True)
    """
    return p**counted_degree(n, len(P) - 1, p) <= FIELD_SIZE_LIMIT


def _log_histogram(reduced: list[int], n: int, F: _LogField) -> list[int]:
    """``H[c]``: the number of ``x`` in the field ``F`` with ``P(x)``
    nonzero of logarithm ``c`` modulo ``n`` (``P`` reduced, highest degree
    first)."""
    order = F.size - 1
    coefficients = [F.from_int(c) for c in reduced]
    histogram = [0] * n
    value = coefficients[-1]
    if value >= 0:
        histogram[value % n] += 1
    for k in range(order):
        value = coefficients[0]
        for c in coefficients[1:]:
            value = F.add(F.mul(value, k), c)
        if value >= 0:
            histogram[value % n] += 1
    return histogram


def _norm_exponent(F: _LogField, base: _LogField) -> int:
    """The logarithm, in the prime field ``base``, of the norm to the prime
    field of the primitive element of ``F``: ``t**((q - 1)/(p - 1))``,
    an element of the prime field (whose codes are its integers)."""
    target = (F.size - 1) // (base.size - 1)
    for c in range(1, base.size):
        if F.log[c] == target:
            return base.log[c]
    raise ValueError('no norm')   # pragma: no cover (the norm is in the prime field)


def _cyclotomic_coefficients(n: int) -> list[int]:
    """The ``n``-th cyclotomic polynomial, integer coefficients, highest
    degree first."""
    result = [1] + [0] * (n - 1) + [-1]
    for d in range(1, n):
        if n % d == 0:
            divisor = _cyclotomic_coefficients(d)
            quotient: list[int] = []
            for i in range(len(result) - len(divisor) + 1):
                c = result[i]
                quotient.append(c)
                for j, b in enumerate(divisor):
                    result[i + j] -= c * b
            result = quotient
    return result


def _auxiliary_prime(n: int, bound: int) -> tuple[int, int]:
    """A prime ``l = 1 (mod n)`` above ``bound`` and a root ``w`` of the
    ``n``-th cyclotomic polynomial modulo ``l`` (the image of a primitive
    ``n``-th root of unity under a ring homomorphism `\\mathbb{Z}[\\zeta_n]
    \\to \\mathbb{Z}/l`; checked on the polynomial itself, so that the map
    is one even if ``l`` were only a probable prime)."""
    cyclotomic = _cyclotomic_coefficients(n)
    t = bound // n + 1
    while True:
        ell = n * t + 1
        t += 1
        if not isprime(ell):
            continue
        for a in range(2, 200):
            w = pow(a, (ell - 1) // n, ell)
            value = 0
            for c in cyclotomic:
                value = (value * w + c) % ell
            if value == 0:
                return ell, w


def _inverse_modulo(a: int, ell: int) -> Optional[int]:
    """The inverse of ``a`` modulo ``ell``, or ``None`` when ``a`` is not a
    unit there."""
    a %= ell
    if a == 0 or math.gcd(a, ell) != 1:
        return None
    return pow(a, -1, ell)


def _newton_coefficients(sums: list[int], count: int, ell: int) -> Optional[list[int]]:
    """``c_0, ..., c_count`` of ``prod(1 - alpha*T)`` modulo ``ell`` from the
    power sums ``sums[i - 1]`` of the ``alpha`` (``k*c_k = -sum(s_i*
    c_(k - i))``); ``None`` when ``k`` is not a unit."""
    c = [1]
    for k in range(1, count + 1):
        total = sum(sums[i - 1] * c[k - i] for i in range(1, k + 1)) % ell
        inverse = _inverse_modulo(k, ell)
        if inverse is None:   # pragma: no cover (l is larger than the degrees)
            return None
        c.append(-total * inverse % ell)
    return c


def _completed(direct: list[list[int]], degrees: list[int], h: int, p: int, n: int, ell: int
               ) -> Optional[list[list[int]]]:
    """The coefficients ``c_0, ..., c_(D_j)`` of every ``L_chi_j`` modulo
    ``ell`` from those up to ``h`` (``direct[j - 1]``), by ``c_(D - k)(chi
    bar)*c_D(chi) == p**(D - k)*c_k(chi)`` (``chi bar = chi_(n - j)``);
    ``None`` when ``c_D`` is not determined (every ``c_(D - k)(chi bar)``
    with ``D - h <= k <= h`` vanishes modulo ``ell``); ``ValueError``
    when the known coefficients contradict the relation."""
    complete: list[list[int]] = []
    for j in range(1, n):
        D = degrees[j - 1]
        own, conjugate = direct[j - 1], direct[n - j - 1]
        known = min(h, D)
        top: Optional[int] = None
        for k in range(max(0, D - h), known + 1):
            inverse = _inverse_modulo(conjugate[D - k], ell)
            if inverse is not None:
                top = pow(p, D - k, ell) * own[k] * inverse % ell
                break
        if top is None:
            return None
        for k in range(max(0, D - h), known + 1):
            if (own[k] * pow(p, D - k, ell) - conjugate[D - k] * top) % ell:
                raise ValueError('the character sums contradict the functional equation')
        coefficients = list(own[:known + 1])
        for k in range(known + 1, D + 1):
            inverse = _inverse_modulo(pow(p, D - k, ell), ell)
            if inverse is None:   # pragma: no cover (l is larger than p)
                return None
            coefficients.append(conjugate[D - k] * top * inverse % ell)
        complete.append(coefficients)
    return complete


def character_l_polynomial(P: Sequence[Fraction], n: int, p: int) -> Optional[list[int]]:
    """The L-polynomial of ``y**n = P`` at a prime ``p = 1 (mod n)`` of good
    reduction (:func:`l_polynomial`), as the product of the polynomials
    ``L_chi`` of the characters of order dividing ``n`` (see the module
    docstring), from the points over the fields of ``p**i`` elements with
    ``i`` up to :func:`counted_degree` (more when a coefficient needed
    vanishes); ``None`` when a larger field than
    :data:`FIELD_SIZE_LIMIT` would be needed. ``ValueError`` when ``p`` is
    not ``1`` modulo ``n`` or the reduction is bad.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.superelliptic import character_l_polynomial, l_polynomial
    >>> P = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(1)]       # x**4 + 1, genus 3
    >>> character_l_polynomial(P, 4, 13) == l_polynomial(P, 4, 13)
    True
    >>> L = character_l_polynomial(P, 4, 149)          # the points over GF(149) only
    >>> len(L), L[6] == 149**3
    (7, True)
    """
    if p % n != 1:
        raise ValueError('%d is not 1 modulo %d' % (p, n))
    reduced = good_reduction(P, n, p)
    if reduced is None:
        raise ValueError('the curve has bad reduction at %d' % p)
    d = len(reduced) - 1
    g = genus(n, d)
    if g == 0:
        return [1]
    degrees = _character_degrees(n, d)
    # the coefficients of L are bounded by binomial(2g, k)*p**(k/2) < 4**g*p**g
    ell, w = _auxiliary_prime(n, 4 * 4**g * p**g)
    powers = [pow(w, i, ell) for i in range(n)]
    base = _log_field(p, 1)
    lc = base.from_int(reduced[0])
    # sums[j - 1][r - 1]: the power sums of the reciprocal roots of L_chi_j
    sums: list[list[int]] = [[] for _ in range(1, n)]
    h = _character_depth(n, d)
    counted = 0
    while True:
        while counted < h:
            counted += 1
            if p**counted > FIELD_SIZE_LIMIT:
                return None
            F = _log_field(p, counted)
            histogram = _log_histogram(reduced, n, F)
            e = _norm_exponent(F, base)
            for j in range(1, n):
                S = sum(H * powers[(j * e * c) % n] for c, H in enumerate(histogram) if H)
                if (j * d) % n == 0:
                    # the places at infinity, rational where chi(lc) == 1
                    S += powers[(j * counted * lc) % n]
                sums[j - 1].append(-S % ell)
        direct: list[list[int]] = []
        for j in range(1, n):
            found = _newton_coefficients(sums[j - 1], min(h, degrees[j - 1]), ell)
            if found is None:   # pragma: no cover
                return None
            direct.append(found)
        complete = _completed(direct, degrees, h, p, n, ell)
        if complete is not None:
            break
        h += 1
    product = [1]
    for coefficients in complete:
        result = [0] * (len(product) + len(coefficients) - 1)
        for i, a in enumerate(product):
            for k, b in enumerate(coefficients):
                result[i + k] = (result[i + k] + a * b) % ell
        product = result
    L = [c if c <= ell // 2 else c - ell for c in product]
    if len(L) != 2 * g + 1 or L[0] != 1:
        raise ValueError('the characters do not give a polynomial of degree %d' % (2 * g))
    for k in range(2 * g + 1):
        if abs(L[k]) > math.comb(2 * g, k) * math.isqrt(p**k) + math.comb(2 * g, k) or \
                (k <= g and L[2 * g - k] != p**(g - k) * L[k]):
            raise ValueError('the characters do not give the L-polynomial')
    return L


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
    # the primes 1 modulo n need smaller fields (the characters)
    smallest = min(g, _character_depth(n, d)) if n > 2 else g
    for _ in range(_SCANNED_PRIMES):
        p = nextprime(p)
        if p**smallest > FIELD_SIZE_LIMIT:
            break
        if not is_countable(P, n, p) or good_reduction(P, n, p) is None:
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
    except ValueError:
        # a field beyond the limit (a coefficient of a character vanished)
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


# ---------------------------------------------------------------------------
# The divisor classes modulo p

def _semi_echelon(vectors: list[list[int]], p: int) -> list[list[int]]:
    """A basis of the span of ``vectors`` modulo ``p``: each one reduced by
    the rows kept before it (each normalised at its pivot, zero at the
    earlier pivots), kept when it is not zero."""
    rows: list[list[int]] = []
    pivots: list[int] = []
    for vector in vectors:
        v = [c % p for c in vector]
        for row, column in zip(rows, pivots):
            c = v[column]
            if c:
                v = [(a - c * b) % p for a, b in zip(v, row)]
        column = next((i for i, c in enumerate(v) if c), -1)
        if column < 0:
            continue
        inverse = pow(v[column], -1, p)
        rows.append([c * inverse % p for c in v])
        pivots.append(column)
    return rows


def _nullspace_modulo(rows: list[list[int]], columns: int, p: int) -> list[list[int]]:
    """A basis of the vectors ``v`` with ``row . v == 0`` modulo ``p`` for
    every row (``columns`` entries)."""
    matrix: list[list[int]] = []
    pivots: list[int] = []
    for row in rows:
        v = [c % p for c in row]
        for kept, column in zip(matrix, pivots):
            c = v[column]
            if c:
                v = [(a - c * b) % p for a, b in zip(v, kept)]
        column = next((i for i, c in enumerate(v) if c), -1)
        if column < 0:
            continue
        inverse = pow(v[column], -1, p)
        v = [c * inverse % p for c in v]
        # keep the matrix reduced: the new pivot column cleared above
        for i, kept in enumerate(matrix):
            c = kept[column]
            if c:
                matrix[i] = [(a - c * b) % p for a, b in zip(kept, v)]
        matrix.append(v)
        pivots.append(column)
        if len(matrix) == columns:
            return []
    basis: list[list[int]] = []
    pivot_set = set(pivots)
    for free in range(columns):
        if free in pivot_set:
            continue
        vector = [0] * columns
        vector[free] = 1
        for kept, column in zip(matrix, pivots):
            vector[column] = -kept[free] % p
        basis.append(vector)
    return basis


#: a divisor class of the curve modulo p (:class:`ModularJacobian`): the
#: values at the points of the curve of a basis of ``H^0(2*D_0 - A)``
#: for an effective ``A`` of the degree of ``D_0`` with ``A - D_0`` in
#: the class
DivisorClass = list[list[int]]


class ModularJacobian:
    """The group of the divisor classes of degree zero of the smooth
    projective curve ``y**n = P`` over `\\mathbb F_p` (``P`` squarefree
    modulo ``p``, of degree ``d``; a prime of good reduction), by the
    linear algebra of Khuri-Makdisi [KhuriMakdisi]_.

    ``D_0 = c_0*I``, ``I`` the sum of the ``gcd(n, d)`` places at
    infinity (where ``x`` has a pole of order ``e = n/gcd(n, d)`` and
    ``y`` one of order ``d/gcd(n, d)``), of degree ``d_0 = c_0*gcd(n, d)
    >= 2*g + 1``; the functions with poles at infinity only are the
    polynomials in ``x``, ``y`` (the affine curve is smooth), so that
    ``V_k = H^0(k*D_0)`` is spanned by the monomials ``x**a*y**i``
    (``i < n``) with ``e*a + i*d/gcd(n, d) <= k*c_0``, of dimension
    ``k*d_0 + 1 - g``. A function is represented by its values at more
    than ``5*d_0`` affine points of the curve over `\\mathbb F_p`, which
    determine every function of ``V_5`` (one which vanishes there has
    more zeros than poles). A class ``x`` is the subspace ``W_A =
    H^0(2*D_0 - A)`` of ``V_2`` for an effective ``A`` of degree ``d_0``
    with ``A ~ D_0 + x`` (:data:`DivisorClass`); every space below has
    degree at least ``2*g + 1``, so it has no base points and the products
    of the spaces are onto (Mumford, Castelnuovo), on which the
    following identities rest:

    - for ``s`` in ``W_A``, ``div(s) = A + A' - 2*D_0`` with ``A'`` effective
      and ``W_A' = {v in V_2 : v*W_A in s*V_2}``: ``A' ~ D_0 - x``
      (:meth:`negative`);
    - with ``W_A'`` the negative of ``x`` and ``b`` in ``W_B``, ``div(b) = B +
      B_1 - 2*D_0``, ``H^0(3*D_0 - A') = W_A'*V_1`` and ``Y = H^0(3*D_0 - A'
      - B_1) = {h in V_3 : h*W_B in b*H^0(3*D_0 - A')}``; for ``h`` in ``Y``,
      ``div(h) = A' + B_1 + E - 3*D_0`` with ``E ~ D_0 + x + y`` and ``W_E =
      {v in V_2 : v*Y in h*V_2}`` (:meth:`add`);
    - ``x`` is zero when ``H^0(D_0 - A) = {v in V_1 : v*W_A' in a*V_1}``
      (``a`` the element of ``W_A`` of the negative ``W_A'``) is not zero
      (:meth:`is_zero`).

    ``ValueError`` when the curve has fewer points over `\\mathbb F_p`
    than needed (``more`` more than ``5*d_0``, for the poles of the
    functions of :meth:`from_space`), or bad reduction.

    >>> from sympy_extras.integrals.superelliptic import ModularJacobian
    >>> J = ModularJacobian([1, 0, 0, 2], 3, 43)        # y**3 = x**3 + 2 over GF(43), genus one
    >>> J.genus, J.degree
    (1, 3)
    >>> J.is_zero(J.zero()), J.is_zero(J.add(J.zero(), J.zero()))
    (True, True)

    References
    ==========

    .. [KhuriMakdisi] K. Khuri-Makdisi, *Linear algebra algorithms for
       divisors on an algebraic curve*, Math. Comp. 73 (2004), 333-357.
    """

    def __init__(self, P: Sequence[int], n: int, p: int, more: int = 0, excluded: Sequence[int] = ()) -> None:
        if good_reduction([Fraction(c) for c in P], n, p) is None:
            raise ValueError('bad reduction at %d' % p)
        reduced = [c % p for c in P]
        d = len(reduced) - 1
        self.p: Final[int] = p
        self.n: Final[int] = n
        self.genus: Final[int] = genus(n, d)
        at_infinity = math.gcd(n, d)
        self.e: Final[int] = n // at_infinity
        self.f: Final[int] = d // at_infinity
        self.c0: Final[int] = -(-(2 * self.genus + 1) // at_infinity)
        self.degree: Final[int] = self.c0 * at_infinity
        roots: dict[int, list[int]] = {}
        for y in range(p):
            roots.setdefault(pow(y, n, p), []).append(y)
        needed = 5 * self.degree + 1 + more
        skip = {c % p for c in excluded}
        points: list[tuple[int, int]] = []
        for x0 in range(p):
            if x0 in skip:
                continue
            value = 0
            for c in reduced:
                value = (value * x0 + c) % p
            for y0 in roots.get(value, []):
                points.append((x0, y0))
            if len(points) >= needed:
                break
        if len(points) < needed:
            raise ValueError('too few points over GF(%d)' % p)
        self.points: Final[list[tuple[int, int]]] = points[:needed]
        self._spaces: dict[int, list[list[int]]] = {}

    def monomials(self, k: int) -> list[tuple[int, int]]:
        """The exponents ``(a, i)`` of the monomials ``x**a*y**i`` spanning
        ``V_k = H^0(k*D_0)``."""
        bound = k * self.c0
        return [(a, i) for i in range(self.n) for a in range((bound - self.f * i) // self.e + 1)
                if self.f * i <= bound]

    def values(self, coefficients: Sequence[Sequence[int]]) -> list[int]:
        """The values at the points of ``sum(U_i*y**i)``, ``coefficients[i]``
        the coefficients of the polynomial ``U_i`` (highest degree first)."""
        p = self.p
        result: list[int] = []
        for x0, y0 in self.points:
            total = 0
            power = 1
            for U in coefficients:
                value = 0
                for c in U:
                    value = (value * x0 + c) % p
                total = (total + value * power) % p
                power = power * y0 % p
            result.append(total)
        return result

    def space(self, k: int) -> list[list[int]]:
        """The values at the points of the monomials spanning ``V_k``."""
        found = self._spaces.get(k)
        if found is None:
            p = self.p
            found = [[pow(x0, a, p) * pow(y0, i, p) % p for x0, y0 in self.points] for a, i in self.monomials(k)]
            if len(found) != k * self.degree + 1 - self.genus:   # pragma: no cover (Riemann-Roch)
                raise ValueError('the monomials do not span H^0(k*D_0)')
            self._spaces[k] = found
        return found

    def _colon(self, W: list[list[int]], s: list[int], base: list[list[int]], target: list[list[int]],
               expected: int) -> list[list[int]]:
        """The values of a basis of ``{v in span(target) : v*w in
        s*span(base) for every w in W}``: the conditions of one ``w`` after
        the other on the space left, until it has the ``expected``
        dimension (the space sought is in it, so it is that space)."""
        p = self.p
        size = len(self.points)
        product = [[a * b % p for a, b in zip(s, t)] for t in base]
        annihilator = _nullspace_modulo(product, size, p)
        space = target
        for w in W:
            if len(space) <= expected:
                break
            weighted = [[a * b % p for a, b in zip(alpha, w)] for alpha in annihilator]
            equations = [[sum(a * b for a, b in zip(weights, v)) % p for v in space] for weights in weighted]
            kernel = _nullspace_modulo(equations, len(space), p)
            space = [[sum(c * v[i] for c, v in zip(vector, space) if c) % p for i in range(size)] for vector in kernel]
        return space

    def _checked(self, W: list[list[int]], dimension: int) -> list[list[int]]:
        if len(W) != dimension:   # pragma: no cover (the spaces have no base points)
            raise ValueError('a space of dimension %d instead of %d' % (len(W), dimension))
        return W

    def zero(self) -> DivisorClass:
        """The class zero: ``A = D_0``, ``W_A = V_1``."""
        return self.space(1)

    def from_space(self, U: list[list[int]]) -> DivisorClass:
        """The class of ``-E`` from the values ``U`` of a basis of ``H^0(D_0 -
        E)`` for a divisor ``E`` of degree zero (functions which may have
        poles at finite points, away from the points): for ``f`` in it,
        ``A = div(f) + D_0 - E`` is effective with ``A ~ D_0 - E``, and
        ``W_A = {v in V_2 : v*H^0(D_0 - E) in f*V_2}``."""
        dimension = self.degree + 1 - self.genus
        return self._checked(self._colon(U, U[0], self.space(2), self.space(2), dimension), dimension)

    def negative(self, A: DivisorClass) -> DivisorClass:
        """The class ``-x`` (with the element ``A[0]`` of ``W_A``)."""
        dimension = self.degree + 1 - self.genus
        return self._checked(self._colon(A, A[0], self.space(2), self.space(2), dimension), dimension)

    def add(self, A: DivisorClass, B: DivisorClass) -> DivisorClass:
        """The class ``x + y``."""
        p = self.p
        dimension = self.degree + 1 - self.genus
        negative = self.negative(A)
        b = B[0]
        H3 = _semi_echelon([[u * v % p for u, v in zip(w, m)] for w in negative for m in self.space(1)], p)
        self._checked(H3, 2 * self.degree + 1 - self.genus)
        Y = self._checked(self._colon(B, b, H3, self.space(3), dimension), dimension)
        return self._checked(self._colon(Y, Y[0], self.space(2), self.space(2), dimension), dimension)

    def is_zero(self, A: DivisorClass) -> bool:
        """Whether ``x`` is zero: ``H^0(D_0 - A)`` is not."""
        negative = self.negative(A)
        return bool(self._colon(negative, A[0], self.space(1), self.space(1), 0))

    def multiple(self, A: DivisorClass, m: int) -> DivisorClass:
        """The class ``m*x`` (``m >= 0``), by doublings and additions."""
        result: Optional[DivisorClass] = None
        addend = A
        while m:
            if m & 1:
                result = addend if result is None else self.add(result, addend)
            m >>= 1
            if m:
                addend = self.add(addend, addend)
        return result if result is not None else self.zero()

    def order(self, A: DivisorClass, multiple: int) -> int:
        """The order of ``x`` when it divides ``multiple``, otherwise zero:
        for each prime ``q`` with ``q**v`` dividing ``multiple`` exactly,
        ``(multiple/q**v)*x`` multiplied by ``q`` until it vanishes."""
        if multiple == 1:
            return 1 if self.is_zero(A) else 0
        order = 1
        for q, v in factorint(multiple).items():
            Y = self.multiple(A, multiple // q**v)
            j = 0
            while not self.is_zero(Y):
                if j == v:
                    return 0
                Y = self.multiple(Y, q)
                j += 1
            order *= q**j
        return order
