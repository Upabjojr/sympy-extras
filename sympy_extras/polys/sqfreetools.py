"""Square-free decomposition of dense univariate polynomials.

Over a domain of characteristic zero, Yun's algorithm: with ``g = gcd(f,
f')``, ``w = f/g`` and ``y = f'/g``, the factor of multiplicity ``i`` is
``gcd(w, y - w')`` at step ``i``, with ``w`` and ``y`` replaced by their
quotients. In characteristic ``p`` the derivative may vanish (``f`` is then
a polynomial ``g(x**p)``), so the factors of multiplicities divisible by
``p`` are found recursively, from the ``p``-th root when the coefficients
have one, and otherwise (``x**3 + y`` over ``GF(3)(y)``, square-free
although its derivative vanishes) from the decomposition of ``g``. The
product of the result is ``f``: over a ring the units go into the content.

Examples
========

>>> from sympy_extras.polys.domains import ZZ, GF
>>> from sympy_extras.polys.sqfreetools import dup_sqf_list, dup_sqf_part, dup_sqf_p
>>> dup_sqf_list([1, -4, 6, -4, 1], ZZ)
(1, [([1, -1], 4)])
>>> dup_sqf_list([2, 0, -4, 0, 2], ZZ)
(2, [([1, 0, -1], 2)])
>>> dup_sqf_part([1, -4, 6, -4, 1], ZZ), dup_sqf_p([1, 0, -1], ZZ), dup_sqf_p([1, 0, 0], ZZ)
([1, -1], True, False)
>>> dup_sqf_list([1, 0, 0, 0, 0, 0, 1], GF(3))
(1, [([1, 0, 1], 3)])

References
==========

.. [1] D. Y. Y. Yun, *On square-free decomposition algorithms*, SYMSAC
       '76, 26-35.
.. [2] K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
       Algebra*, Kluwer, 1992, Section 8.2 (square-free factorization).
"""
from __future__ import annotations

from typing import TypeVar

from .densearith import dup_exquo, dup_mul, dup_mul_ground, dup_sub
from .densebasic import dup_LC, dup_degree, dup_strip
from .densetools import dup_decompose_content, dup_diff, dup_monic, dup_primitive
from .euclidtools import _canonical, dup_gcd

from .domains.domain import Domain

__all__ = ['dup_sqf_list', 'dup_sqf_part', 'dup_sqf_p', 'dup_sqf_norm_content']

T = TypeVar('T')


def dup_sqf_norm_content(f: list[T], K: Domain[T]) -> tuple[T, list[T]]:
    """The content (with the sign of the leading coefficient in an ordered
    domain, the leading coefficient over a field) and the primitive, or
    monic, part."""
    if not f:
        return K.zero, []
    if K.is_field:
        lc = dup_LC(f, K)
        return lc, dup_monic(f, K)
    return dup_decompose_content(f, K)


def dup_sqf_list(f: list[T], K: Domain[T]) -> tuple[T, list[tuple[list[T], int]]]:
    """The content and the square-free factors with their multiplicities,
    in increasing order of multiplicity: ``f = content * prod g_i**i``,
    each ``g_i`` primitive (monic over a field) and square-free, pairwise
    coprime."""
    content, part = dup_sqf_norm_content(f, K)
    if dup_degree(part) <= 0:
        return content, []
    factors = _yun(part, K) if K.characteristic == 0 else _sqf_list_positive_characteristic(part, K, K.characteristic)
    if K.is_field:
        return content, factors
    # the factors are canonical, so that a unit of the primitive part
    # (-1 or I in ZZ_I, a rational number in QQ[y]) goes into the content
    factors = [(_canonical(g, K), i) for g, i in factors]
    leading = K.one
    for g, i in factors:
        leading = K.mul(leading, K.pow(dup_LC(g, K), i))
    return K.mul(content, K.exquo(dup_LC(part, K), leading)), factors


def _yun(f: list[T], K: Domain[T]) -> list[tuple[list[T], int]]:
    derivative = dup_diff(f, 1, K)
    g = dup_gcd(f, derivative, K)
    if dup_degree(g) <= 0:
        return [(f, 1)]
    w = dup_exquo(f, g, K)
    y = dup_exquo(derivative, g, K)
    factors: list[tuple[list[T], int]] = []
    i = 1
    while dup_degree(w) > 0:
        z = dup_sub(y, dup_diff(w, 1, K), K)
        h = dup_gcd(w, z, K)
        if dup_degree(h) > 0:
            factors.append((h, i))
            w = dup_exquo(w, h, K)
            y = dup_exquo(z, h, K)
        else:
            y = z
        i += 1
    return factors


def _has_pth_root(f: list[T], p: int, K: Domain[T]) -> bool:
    """Whether ``f`` (primitive, or monic over a field) is a unit times a
    ``p``-th power."""
    n = dup_degree(f)
    return (all(K.is_zero(c) or (n - i) % p == 0 for i, c in enumerate(f))
            and all(K.is_zero(d) for c in f for d in K.derivations(c)))


def _pth_root(f: list[T], p: int, K: Domain[T]) -> list[T]:
    """``g`` with ``g(x)**p = f(x)``: the coefficients of the powers of
    ``x**p`` replaced by their ``p``-th roots."""
    return [K.pth_root(f[i]) for i in range(0, dup_degree(f) + 1, p)]


def _pth_power_part(f: list[T], K: Domain[T]) -> list[T]:
    """The product of the irreducible factors of the square-free ``f``
    (primitive, or monic over a field) whose coefficients are ``p``-th
    powers up to a common factor: a factor ``q`` divides ``D(f)``, ``D`` a
    derivation of the coefficients, exactly when it divides ``D(q)``, of
    lower degree in the variables of the coefficients: when ``D(q) = 0``."""
    result = f
    for j in range(len(K.derivations(K.one))):
        image = dup_strip([K.derivations(c)[j] for c in f], K)
        if image:
            result = dup_gcd(result, image, K)
    return result


def _sqf_list_positive_characteristic(f: list[T], K: Domain[T], p: int) -> list[tuple[list[T], int]]:
    """The square-free decomposition in the characteristic ``p``, of a
    primitive ``f`` (monic over a field). An irreducible factor ``h`` with
    ``h' = 0`` exists when ``K`` is not perfect (``x**3 + y`` over
    ``GF(3)(y)``): it is found through ``f = g(x**p)``, where a factor
    ``q`` of ``g`` gives an irreducible ``q(x**p)``, or a ``p``-th power
    when the coefficients of ``q`` are ``p``-th powers."""
    f = _canonical(f, K)
    if dup_degree(f) <= 0:
        return []
    derivative = dup_diff(f, 1, K)
    found: dict[int, list[T]] = {}

    def record(h: list[T], i: int) -> None:
        if dup_degree(h) > 0:
            found[i] = dup_mul(found[i], h, K) if i in found else h

    if derivative:
        g = dup_gcd(f, derivative, K)
        w = dup_exquo(f, g, K)
        # w is the product of the separable factors with multiplicity prime to p, each once
        i = 1
        while dup_degree(w) > 0:
            g_w = dup_gcd(g, w, K)
            record(dup_exquo(w, g_w, K), i)
            w = g_w
            g = dup_exquo(g, g_w, K)
            i += 1
        g = _canonical(g, K)
    else:
        g = f
    if dup_degree(g) > 0:
        # what remains is a polynomial in x**p
        if _has_pth_root(g, p, K):
            for h, j in _sqf_list_positive_characteristic(_pth_root(g, p, K), K, p):
                record(h, j*p)
        else:
            for h, j in _sqf_list_positive_characteristic(g[::p], K, p):
                powers = _canonical(_pth_power_part(h, K), K)
                record(_inflate(dup_exquo(h, powers, K), p, K), j)
                if dup_degree(powers) > 0:
                    record(_canonical(_pth_root(_inflate(powers, p, K), p, K), K), j*p)
    return [(_canonical(found[i], K), i) for i in sorted(found)]


def _inflate(f: list[T], p: int, K: Domain[T]) -> list[T]:
    """``f(x**p)``."""
    result: list[T] = []
    for c in f[:-1]:
        result.append(c)
        result.extend(K.zero for _ in range(p - 1))
    return result + f[-1:]


def dup_sqf_part(f: list[T], K: Domain[T]) -> list[T]:
    """The product of the square-free factors (primitive over a ring,
    monic over a field)."""
    content, factors = dup_sqf_list(f, K)
    if not f:
        return []
    result: list[T] = [K.one]
    for g, _ in factors:
        result = dup_mul(result, g, K)
    if K.is_field:
        return dup_monic(result, K)
    _, part = dup_primitive(result, K)
    return part if not K.is_ordered or not K.is_negative(dup_LC(part, K)) else dup_mul_ground(part, K.neg(K.one), K)


def dup_sqf_p(f: list[T], K: Domain[T]) -> bool:
    """Whether ``f`` is square-free (the zero polynomial is not)."""
    if not f:
        return False
    if dup_degree(f) <= 0:
        return True
    if dup_degree(dup_gcd(f, dup_diff(f, 1, K), K)) <= 0:
        return True
    if K.characteristic == 0 or not K.derivations(K.one):
        return False
    # over a field which is not perfect f' vanishes for the irreducible x**p - y too
    return all(i == 1 for _, i in dup_sqf_list(f, K)[1])
