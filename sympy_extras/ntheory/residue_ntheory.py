r"""Square roots modulo an integer.

``sqrt_mod_all(a, n)`` lists every ``x`` in ``[0, |n|)`` with ``x**2 = a``
modulo ``n``: the roots modulo each prime power of ``n``, combined by the
Chinese remainder theorem. Modulo an odd prime the root is found by the
Tonelli–Shanks algorithm; it is lifted to the powers of the prime by
Hensel's lemma, one digit at a time. A root ``r`` with ``2*r`` invertible
modulo ``p`` has one lift; the others (``p = 2``, or ``p`` dividing ``r``)
have either ``p`` lifts or none, as the derivative of ``x**2 - a``
vanishes there, so that every lift of a root which is a root modulo the
next power is one.

``sqrt_mod(a, n)`` is the least of them, or ``None``. The names are those
of SymPy's ``sympy.ntheory.residue_ntheory``, where ``sqrt_mod`` returns
the list instead when it is given ``all_roots=True``; here the list has a
function of its own, so that each function returns one type.

Examples
========

>>> from sympy_extras.ntheory.residue_ntheory import sqrt_mod, sqrt_mod_all
>>> sqrt_mod_all(4, 15), sqrt_mod(4, 15)
([2, 7, 8, 13], 2)
>>> sqrt_mod_all(0, 27), sqrt_mod(3, 7)
([0, 9, 18], None)
>>> sqrt_mod_all(17, 32)
[7, 9, 23, 25]

References
==========

.. [1] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer, 1993, Algorithm 1.5.1 (Tonelli–Shanks).
.. [2] R. Crandall, C. Pomerance, *Prime Numbers: A Computational
       Perspective*, 2nd ed., Springer, 2005, Section 2.3.2 (Hensel
       lifting).
"""
from __future__ import annotations

from typing import Optional

from .factor_ import factorint
from .primetest import jacobi_symbol

__all__ = ['sqrt_mod', 'sqrt_mod_all']


def _sqrt_mod_prime(a: int, p: int) -> Optional[int]:
    """A square root of ``a`` modulo the prime ``p``, or ``None``."""
    a %= p
    if a == 0 or p == 2:
        return a
    if jacobi_symbol(a, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1)//4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while jacobi_symbol(z, p) != -1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1)//2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2*t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b*b % p, t*b*b % p, r*b % p
    return r


def _sqrt_mod_prime_power(a: int, p: int, e: int) -> list[int]:
    """Every square root of ``a`` modulo ``p**e``, ``p`` prime."""
    r0 = _sqrt_mod_prime(a, p)
    if r0 is None:
        return []
    roots = {r0, (-r0) % p}
    pk = p
    for _ in range(e - 1):
        lifted: set[int] = set()
        pk1 = pk*p
        for r in roots:
            if p != 2 and r % p:
                # simple root: the unique lift r + t*p**k
                t = (a - r*r)//pk*pow(2*r, -1, p) % p
                lifted.add(r + t*pk)
            elif (r*r - a) % pk1 == 0:
                # the derivative vanishes modulo p: every lift or none
                lifted.update(r + t*pk for t in range(p))
        roots = lifted
        pk = pk1
        if not roots:
            return []
    return sorted(roots)


def sqrt_mod_all(a: int, n: int) -> list[int]:
    """Every ``x`` in ``[0, |n|)`` with ``x**2 = a`` modulo ``n``, sorted;
    ``n`` must not be 0.

    Examples
    ========

    >>> from sympy_extras.ntheory.residue_ntheory import sqrt_mod_all
    >>> sqrt_mod_all(1, 8), sqrt_mod_all(-1, 5), sqrt_mod_all(2, 3)
    ([1, 3, 5, 7], [2, 3], [])
    """
    n = abs(n)
    if n == 0:
        raise ValueError('the modulus must not be 0')
    roots = [0]
    modulus = 1
    for p, e in factorint(n).items():
        pe = p**e
        local = _sqrt_mod_prime_power(a % pe, p, e)
        if not local:
            return []
        inverse = pow(modulus, -1, pe)
        roots = [r + modulus*((s - r)*inverse % pe) for r in roots for s in local]
        modulus *= pe
    return sorted(roots)


def sqrt_mod(a: int, n: int) -> Optional[int]:
    """The least ``x >= 0`` with ``x**2 = a`` modulo ``n``, or ``None``.

    Examples
    ========

    >>> from sympy_extras.ntheory.residue_ntheory import sqrt_mod
    >>> sqrt_mod(11, 43), sqrt_mod(5, 7), sqrt_mod(-1, 13)
    (21, None, 5)
    """
    roots = sqrt_mod_all(a, n)
    return roots[0] if roots else None
