r"""The greatest common divisor of univariate polynomials over a number
field by modular arithmetic.

Let `K = \mathbb{Q}(\alpha)`, `m` the minimal polynomial of `\alpha`, and
`f, g \in K[x]`. For a prime `p` which divides neither the denominators
of `m` nor its discriminant, `\mathbb{Z}_{(p)}[\alpha]` is the integral
closure of `\mathbb{Z}_{(p)}` in `K` and its residue ring
`\mathbb{F}_p[t]/(\bar m)` is a product of finite fields (`\bar m`
squarefree). The monic gcd of `\bar f` and `\bar g` is computed there by
the Euclidean algorithm, which fails when a leading coefficient is a zero
divisor (the prime is then skipped); the images for several primes are
combined by the Chinese remainder theorem and the rational coordinates of
the coefficients recovered by rational reconstruction [Encarnacion]_,
[LangemyrMcCallum]_.

**Why the answer is right.** When the coordinates of `f` and `g` are
`p`-integral and their leading coefficients are units modulo `p` (the
first step of the Euclidean algorithm inverts them), `f/\operatorname{lc}
f` is monic over the ring `\mathbb{Z}_{(p)}[\alpha]`, which is integrally
closed; the monic gcd `h` of `f` and `g` over `K` divides it, so that its
coefficients are integral there too and its image divides the gcd `h_p`
found modulo `p`: `\deg h \le \deg h_p`. A gcd of degree zero modulo such
a prime therefore proves `h = 1`; otherwise a reconstructed monic
candidate of degree `\deg h_p` which divides `f` and `g` exactly (checked
by division over `K`) divides `h` and has at least its degree, hence is
`h`. Nothing unproved is returned: when the primes run out the Euclidean
algorithm over `K` decides.

References
==========

.. [Encarnacion] M. J. Encarnación, *Computing GCDs of polynomials over
   algebraic number fields*, J. Symbolic Comput. 20 (1995), 299–313.
.. [LangemyrMcCallum] L. Langemyr, S. McCallum, *The computation of
   polynomial greatest common divisors over an algebraic number field*,
   J. Symbolic Comput. 8 (1989), 429–448.
.. [Wang] P. S. Wang, *A p-adic algorithm for univariate partial
   fractions*, SYMSAC 1981 (rational reconstruction).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt
from typing import Final, Optional

from sympy_extras.ntheory.generate import prevprime

from ..domains.algebraicfield import AlgebraicField

__all__ = ['dup_algebraic_gcd', 'dup_zz_modular_gcd']

#: an element of `\mathbb{F}_p[t]/(\bar m)`: its coordinates, lowest
#: degree first, of the length of the degree of the field
Residue = list[int]

#: the primes used, the largest below `2^{61}` first
_PRIMES: list[int] = []

#: the number of primes tried before the Euclidean algorithm over the
#: field takes over
PRIME_LIMIT = 40

#: per minimal polynomial: its integral form (lowest degree first), its
#: leading coefficient and its discriminant
_FIELD_DATA: dict[tuple[Fraction, ...], tuple[list[int], int, int]] = {}


def _prime(i: int) -> int:
    while len(_PRIMES) <= i:
        _PRIMES.append(prevprime(_PRIMES[-1] if _PRIMES else 2**61))
    return _PRIMES[i]


def _field_data(K: AlgebraicField) -> tuple[list[int], int, int]:
    key = tuple(K.minpoly)
    found = _FIELD_DATA.get(key)
    if found is None:
        from ..domains.integerring import ZZ
        from ..euclidtools import dup_discriminant
        integral, _ = K.cleared(K.minpoly)
        discriminant = dup_discriminant(integral, ZZ) if len(integral) > 2 else 1
        found = (list(reversed(integral)), integral[0], discriminant)
        _FIELD_DATA[key] = found
    return found


class _Residues:
    """The ring `\\mathbb{F}_p[t]/(\\bar m)`."""

    __slots__ = ('p', 'k', 'm')

    def __init__(self, integral: list[int], p: int) -> None:
        inverse = pow(integral[-1], -1, p)
        self.p: Final[int] = p
        self.k: Final[int] = len(integral) - 1
        # the monic reduction, lowest degree first, without its leading one
        self.m: Final[list[int]] = [c * inverse % p for c in integral[:-1]]

    def mul(self, a: Residue, b: Residue) -> Residue:
        p, k = self.p, self.k
        if k == 1:
            return [a[0] * b[0] % p]
        product = [0] * (2 * k - 1)
        for i, u in enumerate(a):
            if u:
                for j, v in enumerate(b):
                    product[i + j] += u * v
        m = self.m
        for i in range(2 * k - 2, k - 1, -1):
            c = product[i] % p
            if c:
                for j in range(k):
                    product[i - k + j] -= c * m[j]
        return [c % p for c in product[:k]]

    def inverse(self, a: Residue) -> Optional[Residue]:
        """The inverse, ``None`` for a zero divisor."""
        p, k = self.p, self.k
        if k == 1:
            return [pow(a[0], -1, p)] if a[0] else None
        # the extended Euclidean algorithm on m and a over F_p, polynomials
        # lowest degree first
        r0 = self.m + [1]
        r1 = _trimmed(list(a))
        s0: list[int] = []
        s1: list[int] = [1]
        while len(r1) > 1:
            inverse = pow(r1[-1], -1, p)
            while len(r0) >= len(r1):
                c = r0[-1] * inverse % p
                shift = len(r0) - len(r1)
                if c:
                    for j, v in enumerate(r1):
                        r0[shift + j] = (r0[shift + j] - c * v) % p
                    s0 = _sub_shifted(s0, s1, c, shift, p)
                r0 = _trimmed(r0)
                if not r0:
                    return None
            r0, r1 = r1, r0
            s0, s1 = s1, s0
        if not r1:
            return None
        inverse = pow(r1[0], -1, p)
        result = [c * inverse % p for c in s1] + [0] * k
        return result[:k]


def _trimmed(a: list[int]) -> list[int]:
    while a and not a[-1]:
        a.pop()
    return a


def _sub_shifted(a: list[int], b: list[int], c: int, shift: int, p: int) -> list[int]:
    """``a - c t^shift b`` over `\\mathbb{F}_p`, lowest degree first."""
    result = a + [0] * max(0, len(b) + shift - len(a))
    for j, v in enumerate(b):
        result[shift + j] = (result[shift + j] - c * v) % p
    return _trimmed(result)


def _is_zero(a: Residue) -> bool:
    return not any(a)


def _monic(f: list[Residue], R: _Residues) -> Optional[list[Residue]]:
    inverse = R.inverse(f[0])
    if inverse is None:
        return None
    return [R.mul(c, inverse) for c in f]


def _strip(f: list[Residue]) -> list[Residue]:
    i = 0
    while i < len(f) and _is_zero(f[i]):
        i += 1
    return f[i:]


def _remainder(f: list[Residue], g: list[Residue], R: _Residues) -> list[Residue]:
    """``f`` modulo the monic ``g`` (highest degree first)."""
    p = R.p
    rest = [list(c) for c in f]
    steps = len(rest) - len(g) + 1
    for i in range(steps):
        c = rest[i]
        if _is_zero(c):
            continue
        for j in range(1, len(g)):
            product = R.mul(c, g[j])
            rest[i + j] = [(u - v) % p for u, v in zip(rest[i + j], product)]
    return _strip(rest[max(steps, 0):])


def _gcd_modulo(f: list[Residue], g: list[Residue], R: _Residues) -> Optional[list[Residue]]:
    """The monic gcd over `\\mathbb{F}_p[t]/(\\bar m)` by the Euclidean
    algorithm, ``None`` when a leading coefficient is a zero divisor."""
    a = _monic(f, R)
    b = _monic(g, R)
    if a is None or b is None:
        return None
    while b:
        r = _remainder(a, b, R)
        a = b
        if not r:
            return a
        monic = _monic(r, R)
        if monic is None:
            return None
        b = monic
    return a


def _reduce(f: list[tuple[list[int], int]], k: int, p: int) -> Optional[list[Residue]]:
    """The coefficients (cleared coordinates, highest degree first) modulo
    `p`, ``None`` when a denominator vanishes."""
    result: list[Residue] = []
    for numerators, denominator in f:
        if denominator % p == 0:
            return None
        inverse = pow(denominator, -1, p)
        residue = [c * inverse % p for c in reversed(numerators)]
        result.append(residue + [0] * (k - len(residue)))
    return result


def _reconstruct(a: int, m: int, bound: int) -> Optional[Fraction]:
    """The fraction `n/d \\equiv a \\pmod m` with `|n|, d \\le` ``bound``
    [Wang]_, ``None`` when there is none."""
    r0, r1 = m, a % m
    t0, t1 = 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 == 0 or abs(t1) > bound:
        return None
    fraction = Fraction(r1, t1)
    if fraction.denominator != abs(t1) or (fraction.numerator - a * fraction.denominator) % m:
        return None
    return fraction


def dup_algebraic_gcd(f: list[list[Fraction]], g: list[list[Fraction]], K: AlgebraicField) -> list[list[Fraction]]:
    """The monic gcd of two dense polynomials over the number field ``K``
    (the same as the Euclidean algorithm's).

    >>> from fractions import Fraction
    >>> from sympy_extras.core import sqrt, Integer
    >>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
    >>> from sympy_extras.polys.numberfields.modgcd import dup_algebraic_gcd
    >>> K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
    >>> r = K.alpha  # sqrt(2)
    >>> f = [K.one, K.neg(r)]  # x - sqrt(2)
    >>> g = [K.one, K.zero, K.from_int(-2)]  # x**2 - 2
    >>> dup_algebraic_gcd([K.from_int(3), K.mul(K.from_int(-3), r)], g, K)
    [[Fraction(1, 1)], [Fraction(-1, 1), Fraction(0, 1)]]
    """
    from ..euclidtools import dup_euclid
    if not f or not g or len(f) == 1 or len(g) == 1 or f == g:
        return dup_euclid(f, g, K)
    k = K.degree
    integral, leading, discriminant = _field_data(K)
    cleared_f = [K.cleared(c) for c in f]
    cleared_g = [K.cleared(c) for c in g]
    degree: Optional[int] = None
    images: list[int] = []  # the coordinates of the coefficients, by CRT
    modulus = 1
    previous: Optional[list[list[Fraction]]] = None
    for i in range(PRIME_LIMIT):
        p = _prime(i)
        if leading % p == 0 or discriminant % p == 0:
            continue
        f_p = _reduce(cleared_f, k, p)
        g_p = _reduce(cleared_g, k, p)
        if f_p is None or g_p is None or _is_zero(f_p[0]) or _is_zero(g_p[0]):
            continue
        R = _Residues(integral, p)
        h = _gcd_modulo(f_p, g_p, R)
        if h is None:
            continue
        if len(h) == 1:
            # deg gcd <= deg h_p = 0
            return [K.one]
        if degree is None or len(h) - 1 < degree:
            degree = len(h) - 1
            images = [c for residue in h for c in residue]
            modulus = p
            previous = None
        elif len(h) - 1 > degree:
            continue
        else:
            # the Chinese remainder theorem: x = a mod M, x = b mod p
            inverse = pow(modulus, -1, p)
            flat = [c for residue in h for c in residue]
            images = [a + modulus * ((b - a) * inverse % p) for a, b in zip(images, flat)]
            modulus *= p
        bound = isqrt(modulus // 2)
        candidate: Optional[list[list[Fraction]]] = []
        for j in range(degree + 1):
            coordinates: list[Fraction] = []
            for c in images[j * k:(j + 1) * k]:
                value = _reconstruct(c, modulus, bound)
                if value is None:
                    candidate = None
                    break
                coordinates.append(value)
            if candidate is None:
                break
            element = list(reversed(coordinates))
            while element and not element[0]:
                element.pop(0)
            candidate.append(element)
        if candidate is None:
            previous = None
            continue
        if candidate == previous and _divides(candidate, f, K) and _divides(candidate, g, K):
            return candidate
        previous = candidate
    return dup_euclid(f, g, K)


def _divides(h: list[list[Fraction]], f: list[list[Fraction]], K: AlgebraicField) -> bool:
    """Whether the monic ``h`` divides ``f`` over ``K``."""
    rest = list(f)
    steps = len(rest) - len(h) + 1
    if steps <= 0:
        return False
    for i in range(steps):
        c = rest[i]
        if not c:
            continue
        for j in range(1, len(h)):
            if h[j]:
                rest[i + j] = K.sub(rest[i + j], K.mul(c, h[j]))
    return all(not c for c in rest[steps:])


# The integers: Brown's modular algorithm

#: the number of primes tried before the subresultants take over
ZZ_PRIME_LIMIT = 400


def _gcd_mod(f: list[int], g: list[int], p: int) -> list[int]:
    """The monic gcd over `\\mathbb{F}_p` of two nonzero polynomials
    (highest degree first, reduced, without leading zeros)."""
    a, b = f, g
    while b:
        inverse = pow(b[0], -1, p)
        rest = list(a)
        n = len(b)
        for i in range(len(rest) - n + 1):
            c = rest[i] * inverse % p
            if c:
                for j in range(1, n):
                    rest[i + j] = (rest[i + j] - c * b[j]) % p
        rest = rest[max(len(rest) - n + 1, 0):]
        while rest and not rest[0]:
            rest.pop(0)
        a, b = b, rest
    inverse = pow(a[0], -1, p)
    return [c * inverse % p for c in a]


def _stripped_mod(f: list[int], p: int) -> list[int]:
    """``f`` modulo `p` without its leading zeros (`p` divides at most
    one of the leading coefficients of the primitive polynomials)."""
    reduced = [v % p for v in f]
    i = 0
    while not reduced[i]:
        i += 1
    return reduced[i:]


def _content(f: list[int]) -> int:
    c = 0
    for v in f:
        c = gcd(c, v)
        if c == 1:
            break
    return c


def _exact_quotient(f: list[int], h: list[int]) -> Optional[list[int]]:
    """``f/h`` over the integers when ``h`` divides ``f``, else ``None``."""
    rest = list(f)
    n = len(h)
    steps = len(rest) - n + 1
    if steps <= 0:
        return None
    lead = h[0]
    quotient: list[int] = []
    for i in range(steps):
        q, r = divmod(rest[i], lead)
        if r:
            return None
        quotient.append(q)
        if q:
            for j in range(1, n):
                rest[i + j] -= q * h[j]
    return quotient if not any(rest[steps:]) else None


def dup_zz_modular_gcd(f: list[int], g: list[int]) -> Optional[list[int]]:
    """The gcd of two nonzero polynomials over the integers in the form of
    :func:`~sympy_extras.polys.euclidtools.dup_gcd` (the gcd of the
    contents times the primitive gcd with a positive leading coefficient)
    by Brown's modular algorithm: the monic gcds modulo primes not
    dividing `\\gamma = \\gcd(\\operatorname{lc} f, \\operatorname{lc} g)`,
    scaled to the leading coefficient `\\gamma`, combined by the Chinese
    remainder theorem; a gcd of degree zero modulo such a prime proves
    that the primitive gcd is one, and a stable candidate is accepted when
    it divides both (its degree is at least that of the gcd, whose image
    modulo the prime divides the modular gcd). ``None`` when the primes
    run out (the caller then uses the subresultants).

    >>> from sympy_extras.polys.numberfields.modgcd import dup_zz_modular_gcd
    >>> dup_zz_modular_gcd([6, 0, -6], [4, -8, 4])  # 6 (x**2 - 1), 4 (x - 1)**2
    [2, -2]
    """
    c = gcd(_content(f), _content(g))
    f = [v // _content(f) for v in f]
    g = [v // _content(g) for v in g]
    if len(f) == 1 or len(g) == 1:
        return [c]
    gamma = gcd(f[0], g[0])
    degree = min(len(f), len(g)) - 1
    images: list[int] = []
    modulus = 1
    previous: Optional[list[int]] = None
    for i in range(ZZ_PRIME_LIMIT):
        p = _prime(i)
        if gamma % p == 0:
            continue
        h = _gcd_mod(_stripped_mod(f, p), _stripped_mod(g, p), p)
        if len(h) == 1:
            return [c]
        if len(h) - 1 > degree:
            continue
        scale = gamma % p
        h = [v * scale % p for v in h]
        if len(h) - 1 < degree or not images:
            degree = len(h) - 1
            images, modulus, previous = h, p, None
        else:
            inverse = pow(modulus, -1, p)
            images = [a + modulus * ((b - a) * inverse % p) for a, b in zip(images, h)]
            modulus *= p
        half = modulus // 2
        candidate = [v - modulus if v > half else v for v in images]
        content = _content(candidate)
        candidate = [v // content for v in candidate]
        if candidate[0] < 0:
            candidate = [-v for v in candidate]
        if candidate == previous and _exact_quotient(f, candidate) is not None \
                and _exact_quotient(g, candidate) is not None:
            return [c * v for v in candidate]
        previous = candidate
    return None
