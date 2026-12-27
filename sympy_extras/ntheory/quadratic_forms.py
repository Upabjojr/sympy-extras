r"""Quadratic forms over the integers and the rationals.

Binary forms
============

A binary quadratic form ``f = a*x**2 + b*x*y + c*y**2``
(:class:`BinaryQuadraticForm`) has the discriminant ``D = b**2 - 4*a*c``.
A matrix ``M = (alpha, beta, gamma, delta)`` of ``SL2(Z)`` (the rows
``(alpha, beta)`` and ``(gamma, delta)``) acts by ``(f o M)(x, y) =
f(alpha*x + beta*y, gamma*x + delta*y)``; two forms are *equivalent*
(properly: determinant 1) when one is the other transformed by such a
matrix.

* Definite forms (``D < 0``) are *reduced* when ``|b| <= a <= c`` and ``b
  >= 0`` when ``|b| = a`` or ``a = c``; every class has exactly one reduced
  form (Gauss; [Cohen]_, Algorithm 5.4.2). The class number ``h(D)`` is
  the number of reduced primitive positive definite forms.
* Indefinite forms of nonsquare discriminant are reduced when ``0 < b <
  sqrt(D)`` and ``sqrt(D) - b < 2*|a| < sqrt(D) + b``; the operator
  ``rho`` maps a form to an equivalent one, a reduced form to a reduced
  form, and the reduced forms of a class are one cycle of ``rho``
  ([Cohen]_, Definition 5.6.4, Algorithm 5.6.5, Proposition 5.6.6).
  The narrow class number ``h+(D)`` counts the cycles; the class number
  of the order is ``h+(D)`` when its fundamental unit has norm ``-1`` and
  ``h+(D)/2`` otherwise.
* The proper automorphs of a primitive form are ``((t - b*u)/2, -c*u,
  a*u, (t + b*u)/2)`` for the solutions of ``t**2 - D*u**2 = 4``:
  ``+-1`` (and the units of order 4 and 6 for ``D = -4, -3``) for a
  definite form, ``+-W**k`` for an indefinite one, ``W`` from the
  fundamental solution, found by the continued fraction of ``(D mod 2 +
  sqrt(D))/2`` ([Buell]_, Chapter 3).
* The primitive representations ``f(x, y) = n`` correspond to the roots
  ``B`` of ``B**2 = D`` modulo ``4*n``, ``0 <= B < 2*|n|``, for which ``f``
  is equivalent to ``(n, B, (B**2 - D)/(4*n))``: the first column of the
  matrix of the equivalence is a representation, and the others with the
  same ``B`` are its images by the automorphs ([Buell]_, Theorem 2.6;
  [Cohen]_, Section 5.? on the representation by forms). The
  representations which are not primitive are ``g*(x, y)`` for the
  primitive ones of ``n/g**2``.

Sums of squares
===============

:func:`squares_r` counts the representations ``n = x1**2 + ... + xd**2``
by integers (signs and orders counted): Jacobi's formulas ``r2(n) =
4*(d1(n) - d3(n))``, ``r4(n) = 8*sum(d | n, 4 does not divide d)``,
``r8(n) = 16*sum((-1)**(n + d)*d**3)``; ``r3(n)`` as the sum of ``r2(n -
x**2)`` over ``x``; the others by the same recursion. Gauss's formula
``r3(n) = 12*(H(4*n) - 2*H(n))`` with the Hurwitz class number
:func:`hurwitz_class_number` checks them in the tests.

The equation ``x**2 - D*y**2 = N``
==================================

:func:`pell_fundamental_solutions` returns one solution of each class of
``x**2 - D*y**2 = N``, ``D > 0`` not a square, by SymPy's algorithm for
``diop_DN`` (the convergents of ``sqrt(D)`` for ``1 < N**2 < D``,
Lagrange–Matthews–Mollin otherwise, [Matthews]_), faster for a large
``D``: the period of the continued fraction of ``sqrt(D)`` is walked once
with small integers and its states kept; the expansion of ``(z +
sqrt(D))/|m|`` for each root ``z`` of ``D`` modulo ``m`` stops at its
first reduced state, which either is in the principal cycle (a solution,
at a known distance) or is not (none); the convergents are products of
the matrices ``((a, 1), (1, 0))`` of the partial quotients, multiplied in
a balanced tree. The expansion uses the floor of ``(P + sqrt(D))/Q``
where SymPy's ``PQa`` takes that of ``(P + isqrt(D))/Q``, which differs
for ``Q < 0`` dividing ``P + isqrt(D)``: a fundamental solution may then
be the negative of SymPy's (``(67, 12)`` for ``D = 31``, ``N = 25``,
where SymPy gives ``(-67, -12)``). ``diop_DN`` uses this function for
``D > 10**6`` and keeps SymPy's results below.

Forms over the rationals
========================

The Hilbert symbol ``(a, b)_p`` is ``1`` when ``a*x**2 + b*y**2 = z**2``
has a nonzero solution over the ``p``-adic numbers (``p = 0``: the real
numbers, as in PARI) and ``-1`` otherwise ([Serre]_, Chapter III,
Theorem 1). A nondegenerate form of rank ``n`` with determinant ``d`` and
Hasse invariant ``e = prod((a_i, a_j)_p, i < j)`` of a diagonal form is
isotropic over ``Q_p`` if and only if: ``-d`` is a square (``n = 2``),
``(-1, -d)_p = e`` (``n = 3``), ``d`` is not a square or ``e = (-1,
-1)_p`` (``n = 4``), always (``n >= 5``) ([Serre]_, Chapter IV, Theorem
6); and by the Hasse–Minkowski theorem it is isotropic over ``Q`` if and
only if it is isotropic over every ``Q_p`` and over the reals. Only the
real place, ``2`` and the primes dividing the coefficients of a diagonal
integral form need a check (:func:`anisotropic_place`).

Examples
========

>>> from sympy_extras.ntheory.quadratic_forms import (BinaryQuadraticForm, class_number, squares_r,
...     anisotropic_place)
>>> f = BinaryQuadraticForm(7, 23, 19)
>>> f.discriminant, f.reduced()
(-3, BinaryQuadraticForm(a=1, b=1, c=1))
>>> class_number(-23), class_number(-56), class_number(229)
(3, 4, 3)
>>> sorted(BinaryQuadraticForm(1, 0, 1).representations(25).points)[:4]
[(-5, 0), (-4, -3), (-4, 3), (-3, -4)]
>>> squares_r(2, 25), squares_r(3, 3), squares_r(4, 4)
(12, 8, 24)
>>> anisotropic_place([1, 1, -3])
2

References
==========

.. [Cohen] H. Cohen, *A Course in Computational Algebraic Number Theory*,
   Springer, 1993, Chapter 5.
.. [Buell] D. A. Buell, *Binary Quadratic Forms*, Springer, 1989.
.. [Serre] J.-P. Serre, *A Course in Arithmetic*, Springer, 1973,
   Chapters III and IV.
.. [Matthews] K. Matthews, *The Diophantine equation x**2 - D*y**2 = N,
   D > 0*, Expositiones Math. 18 (2000), 323-331.
.. [Grosswald] E. Grosswald, *Representations of Integers as Sums of
   Squares*, Springer, 1985 (Jacobi's formulas, Gauss's formula for
   three squares).
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py (SymPy 1.14.0), diop_DN only
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: the continued fraction of sqrt(D) walked once with small integers, the
# convergents by products of matrices (pell_fundamental_solutions); the rest is original.
# ---------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd, isqrt, prod
from typing import Final, Optional, Sequence

from .factor_ import divisors, factorint
from .primetest import is_square, jacobi_symbol
from .residue_ntheory import sqrt_mod_all

__all__ = ['Matrix2', 'Vector2', 'BinaryQuadraticForm', 'Representations', 'reduced_forms', 'class_number',
           'hurwitz_class_number', 'fundamental_pell4', 'kronecker_symbol', 'squares_r', 'r2', 'r3', 'r4',
           'hilbert_symbol', 'is_local_square', 'is_locally_isotropic', 'anisotropic_place', 'is_isotropic',
           'rational_diagonalization', 'form_anisotropic_place', 'represents_rationally',
           'pell_fundamental_solutions']

#: the matrix ``((alpha, beta), (gamma, delta))`` as ``(alpha, beta, gamma, delta)``
Matrix2 = tuple[int, int, int, int]
#: a pair ``(x, y)``
Vector2 = tuple[int, int]

IDENTITY: Final[Matrix2] = (1, 0, 0, 1)


def _matmul(m: Matrix2, n: Matrix2) -> Matrix2:
    a, b, c, d = m
    e, f, g, h = n
    return a*e + b*g, a*f + b*h, c*e + d*g, c*f + d*h


def _inverse(m: Matrix2) -> Matrix2:
    """The inverse of a matrix of determinant 1."""
    a, b, c, d = m
    return d, -b, -c, a


def _apply(m: Matrix2, v: Vector2) -> Vector2:
    a, b, c, d = m
    return a*v[0] + b*v[1], c*v[0] + d*v[1]


def _below_root(r: int, D: int) -> bool:
    """Whether ``r < sqrt(D)`` for a nonsquare ``D > 0``."""
    return r < 0 or r*r < D


# ---------------------------------------------------------------------------
# binary forms

@dataclass(frozen=True)
class Representations:
    """The representations of a number by a binary form: every one in
    ``points`` (``automorph`` ``None``: a definite form, or a form of
    square discriminant), or one in each orbit of the group ``+-W**k``
    of the proper automorphs of an indefinite form, ``W`` the
    ``automorph``: then every representation is ``+-W**k*p`` for one
    ``p`` of ``points`` and an integer ``k``."""

    points: tuple[Vector2, ...]
    automorph: Optional[Matrix2]

    def within(self, bound: int) -> set[Vector2]:
        """The representations with ``|x|, |y| <= bound``.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> sorted(BinaryQuadraticForm(1, 0, -2).representations(-1).within(20))
        [(-7, -5), (-7, 5), (-1, -1), (-1, 1), (1, -1), (1, 1), (7, -5), (7, 5)]
        """
        found: set[Vector2] = set()
        if self.automorph is None:
            return {p for p in self.points if abs(p[0]) <= bound and abs(p[1]) <= bound}
        W = self.automorph
        for start in self.points:
            for step in (W, _inverse(W)):
                # the sizes along an orbit (combinations of lambda**k and lambda**-k) form a quasi-convex
                # sequence: once beyond the bound and growing, they stay beyond it
                v = start
                previous: Optional[int] = None
                while True:
                    size = max(abs(v[0]), abs(v[1]))
                    if size <= bound:
                        found.add(v)
                        found.add((-v[0], -v[1]))
                    elif previous is not None and size > previous:
                        break
                    previous = size
                    v = _apply(step, v)
                    if v == start:
                        # the orbit of (0, 0), a representation of 0, which never ended
                        break
        return found


@dataclass(frozen=True)
class BinaryQuadraticForm:
    """The form ``a*x**2 + b*x*y + c*y**2`` with integer coefficients.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
    >>> f = BinaryQuadraticForm(3, 5, -2)
    >>> f(1, 1), f.discriminant, f.is_indefinite
    (6, 49, True)
    >>> f.transform((1, 1, 0, 1))
    BinaryQuadraticForm(a=3, b=11, c=6)
    """

    a: int
    b: int
    c: int

    def __call__(self, x: int, y: int) -> int:
        return self.a*x*x + self.b*x*y + self.c*y*y

    @property
    def discriminant(self) -> int:
        """``b**2 - 4*a*c``."""
        return self.b*self.b - 4*self.a*self.c

    @property
    def content(self) -> int:
        """The greatest common divisor of the coefficients."""
        return gcd(self.a, self.b, self.c)

    @property
    def is_primitive(self) -> bool:
        return self.content == 1

    @property
    def is_positive_definite(self) -> bool:
        return self.discriminant < 0 and self.a > 0

    @property
    def is_negative_definite(self) -> bool:
        return self.discriminant < 0 and self.a < 0

    @property
    def is_indefinite(self) -> bool:
        """``D > 0`` (the form takes both signs)."""
        return self.discriminant > 0

    def transform(self, m: Matrix2) -> BinaryQuadraticForm:
        """The form ``f(alpha*x + beta*y, gamma*x + delta*y)``."""
        al, be, ga, de = m
        a, b, c = self.a, self.b, self.c
        return BinaryQuadraticForm(self(al, ga), 2*a*al*be + b*(al*de + be*ga) + 2*c*ga*de, self(be, de))

    def _check_nonsquare(self) -> int:
        D = self.discriminant
        if D == 0 or is_square(D):
            raise ValueError('the form %s has a square discriminant %d' % (self, D))
        return D

    def is_reduced(self) -> bool:
        """Whether the form is reduced (see the module docstring; a
        negative definite form is reduced when its negative is).

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> BinaryQuadraticForm(2, 1, 3).is_reduced(), BinaryQuadraticForm(2, -2, 3).is_reduced()
        (True, False)
        >>> BinaryQuadraticForm(1, 4, -1).is_reduced(), BinaryQuadraticForm(7, 4, -2).is_reduced()
        (True, False)
        """
        D = self._check_nonsquare()
        a, b, c = self.a, self.b, self.c
        if D < 0:
            if a < 0:
                a, b, c = -a, -b, -c
            if not abs(b) <= a <= c:
                return False
            return b >= 0 or (abs(b) != a and a != c)
        s = isqrt(D)
        return 0 < b <= s and 2*abs(a) + b > s and 2*abs(a) - b <= s

    def rho(self) -> tuple[BinaryQuadraticForm, Matrix2]:
        """The reduction operator of an indefinite form: ``(c, r, (r**2 -
        D)/(4*c))`` with ``r = -b`` modulo ``2*c`` (``-|c| < r <= |c|``
        when ``|c| > sqrt(D)``, ``sqrt(D) - 2*|c| < r < sqrt(D)``
        otherwise), and the matrix ``(0, -1, 1, s)``, ``r = -b + 2*c*s``,
        which maps the form to it ([Cohen]_, Definition 5.6.4).

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> BinaryQuadraticForm(1, 4, -1).rho()
        (BinaryQuadraticForm(a=-1, b=4, c=1), (0, -1, 1, -4))
        """
        D = self._check_nonsquare()
        if D < 0:
            raise ValueError('rho reduces indefinite forms: %s' % (self,))
        b, c = self.b, self.c
        if c == 0:
            raise ValueError('a form with c = 0 has a square discriminant')
        m = 2*abs(c)
        s = isqrt(D)
        if abs(c) > s:
            r = (-b) % m
            if r > abs(c):
                r -= m
        else:
            # the largest r = -b modulo 2|c| below sqrt(D)
            r = s - ((s + b) % m)
        shift = (r + b)//(2*c)
        return BinaryQuadraticForm(c, r, (r*r - D)//(4*c)), (0, -1, 1, shift)

    def reduction(self) -> tuple[BinaryQuadraticForm, Matrix2]:
        """A reduced form equivalent to this one and the matrix ``M`` of
        ``SL2(Z)`` with ``self.transform(M)`` equal to it.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> f = BinaryQuadraticForm(7, 23, 19)
        >>> g, M = f.reduction()
        >>> g, f.transform(M) == g
        (BinaryQuadraticForm(a=1, b=1, c=1), True)
        """
        D = self._check_nonsquare()
        if D < 0:
            if self.a < 0:
                negated, m = BinaryQuadraticForm(-self.a, -self.b, -self.c).reduction()
                return BinaryQuadraticForm(-negated.a, -negated.b, -negated.c), m
            return self._definite_reduction()
        form, matrix = self, IDENTITY
        while not form.is_reduced():
            form, step = form.rho()
            matrix = _matmul(matrix, step)
        return form, matrix

    def _definite_reduction(self) -> tuple[BinaryQuadraticForm, Matrix2]:
        # Cohen, Algorithm 5.4.2, with the matrix carried along
        a, b, c = self.a, self.b, self.c
        matrix = IDENTITY
        while True:
            if not -a < b <= a:
                # b -> b + 2*a*k in (-a, a]: (x, y) -> (x + k*y, y)
                k = (a - b)//(2*a)
                c = a*k*k + b*k + c
                b = b + 2*a*k
                matrix = _matmul(matrix, (1, k, 0, 1))
            if a > c:
                # (a, b, c) -> (c, -b, a): (x, y) -> (-y, x)
                a, b, c = c, -b, a
                matrix = _matmul(matrix, (0, -1, 1, 0))
                continue
            if a == c and b < 0:
                b = -b
                matrix = _matmul(matrix, (0, -1, 1, 0))
            return BinaryQuadraticForm(a, b, c), matrix

    def reduced(self) -> BinaryQuadraticForm:
        """The reduced form of :meth:`reduction`."""
        return self.reduction()[0]

    def cycle(self) -> list[BinaryQuadraticForm]:
        """The cycle of the reduced forms equivalent to an indefinite form,
        from its reduced form by :meth:`rho`.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> BinaryQuadraticForm(1, 4, -1).cycle()
        [BinaryQuadraticForm(a=1, b=4, c=-1), BinaryQuadraticForm(a=-1, b=4, c=1)]
        """
        if self._check_nonsquare() < 0:
            raise ValueError('only indefinite forms have cycles: %s' % (self,))
        start = self.reduced()
        result = [start]
        form = start.rho()[0]
        while form != start:
            result.append(form)
            form = form.rho()[0]
        return result

    def equivalence(self, other: BinaryQuadraticForm) -> Optional[Matrix2]:
        """A matrix ``M`` of ``SL2(Z)`` with ``self.transform(M) ==
        other``, or ``None`` when the forms are not properly equivalent.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> f, g = BinaryQuadraticForm(2, 1, 3), BinaryQuadraticForm(2, -1, 3)
        >>> M = f.equivalence(BinaryQuadraticForm(3, 5, 4))
        >>> f.equivalence(g) is None, M, f.transform(M)
        (True, (0, 1, -1, -1), BinaryQuadraticForm(a=3, b=5, c=4))
        """
        D = self._check_nonsquare()
        if other.discriminant != D:
            return None
        r1, m1 = self.reduction()
        r2, m2 = other.reduction()
        if D < 0:
            return _matmul(m1, _inverse(m2)) if r1 == r2 else None
        form, walk = r1, IDENTITY
        while True:
            if form == r2:
                return _matmul(_matmul(m1, walk), _inverse(m2))
            form, step = form.rho()
            walk = _matmul(walk, step)
            if form == r1:
                return None

    def is_equivalent(self, other: BinaryQuadraticForm) -> bool:
        """Whether the forms are properly equivalent."""
        return self.equivalence(other) is not None

    def _primitive_coefficients(self) -> tuple[int, int, int, int]:
        g = self.content
        return self.a//g, self.b//g, self.c//g, self.discriminant//(g*g)

    def automorphs(self) -> list[Matrix2]:
        """Every proper automorph (``self.transform(M) == self``,
        determinant 1) of a definite form: 2, 4 or 6 of them.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> BinaryQuadraticForm(1, 0, 1).automorphs()
        [(-1, 0, 0, -1), (0, -1, 1, 0), (0, 1, -1, 0), (1, 0, 0, 1)]
        """
        if self._check_nonsquare() > 0:
            raise ValueError('an indefinite form has infinitely many automorphs: see fundamental_automorph')
        a, b, c, D = self._primitive_coefficients()
        result: list[Matrix2] = []
        for u in range(-2, 3):
            square = 4 + D*u*u
            if square < 0:
                continue
            t = isqrt(square)
            if t*t != square:
                continue
            for tt in {t, -t}:
                result.append(((tt - b*u)//2, -c*u, a*u, (tt + b*u)//2))
        return sorted(set(result))

    def fundamental_automorph(self) -> Matrix2:
        """The proper automorph ``W`` of an indefinite form which generates
        all of them with ``-1``: ``((t - b*u)/2, -c*u, a*u, (t + b*u)/2)``
        for the fundamental solution of ``t**2 - D*u**2 = 4``.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> f = BinaryQuadraticForm(1, 0, -2)
        >>> W = f.fundamental_automorph()
        >>> W, f.transform(W) == f
        ((3, 4, 2, 3), True)
        """
        if self._check_nonsquare() < 0:
            raise ValueError('a definite form has finitely many automorphs: see automorphs')
        a, b, c, D = self._primitive_coefficients()
        t, u = fundamental_pell4(D)
        return (t - b*u)//2, -c*u, a*u, (t + b*u)//2

    def representations(self, n: int) -> Representations:
        """The representations ``self(x, y) = n`` (see
        :class:`Representations`): all of them for a definite form or a
        form of square discriminant, one in each orbit of the automorphs
        for an indefinite one. ``ValueError`` when there are infinitely
        many of a form of square discriminant (``n = 0``, or ``D = 0``)
        or of ``n = 0`` and an indefinite form.

        Examples
        ========

        >>> from sympy_extras.ntheory.quadratic_forms import BinaryQuadraticForm
        >>> sorted(BinaryQuadraticForm(1, 1, 1).representations(7).points)
        [(-3, 1), (-3, 2), (-2, -1), (-2, 3), (-1, -2), (-1, 3), (1, -3), (1, 2), (2, -3), (2, 1), (3, -2), (3, -1)]
        >>> r = BinaryQuadraticForm(1, 0, -2).representations(7)
        >>> r.points, r.automorph
        (((3, -1), (3, 1)), (3, 4, 2, 3))
        """
        D = self.discriminant
        if D == 0 or is_square(D):
            return Representations(tuple(sorted(self._split_representations(n))), None)
        g = self.content
        if n % g:
            return Representations((), None if D < 0 else self.fundamental_automorph())
        f = BinaryQuadraticForm(self.a//g, self.b//g, self.c//g)
        m = n//g
        if D < 0:
            if f.a < 0:
                f, m = BinaryQuadraticForm(-f.a, -f.b, -f.c), -m
            if m < 0:
                return Representations((), None)
            if m == 0:
                return Representations(((0, 0),), None)
        elif m == 0:
            # an indefinite form of nonsquare discriminant: (0, 0) only, the orbit of itself
            return Representations(((0, 0),), f.fundamental_automorph())
        points: set[Vector2] = set()
        for d in divisors(m):
            if m % (d*d):
                continue
            for x, y in f._primitive_representations(m//(d*d)):
                points.add((d*x, d*y))
        if D < 0:
            return Representations(tuple(sorted(points)), None)
        return Representations(tuple(sorted(points)), f.fundamental_automorph())

    def _primitive_representations(self, n: int) -> list[Vector2]:
        """The primitive representations of ``n != 0`` by a primitive form
        of nonsquare discriminant: all of them (definite), one in each
        orbit of ``+-W**k`` (indefinite)."""
        D = self.discriminant
        modulus = 4*abs(n)
        result: list[Vector2] = []
        for B in sqrt_mod_all(D, modulus):
            if B >= 2*abs(n):
                continue
            target = BinaryQuadraticForm(n, B, (B*B - D)//(4*n))
            M = self.equivalence(target)
            if M is None:
                continue
            first = (M[0], M[2])
            if D < 0:
                result.extend(_apply(sigma, first) for sigma in self.automorphs())
            else:
                # the representative of +-first with a positive first nonzero coordinate
                result.append(first if first > (0, 0) else (-first[0], -first[1]))
        return result

    def _split_representations(self, n: int) -> set[Vector2]:
        """The representations of ``n`` by a form of square discriminant
        ``r**2``: ``4*a*f = (2*a*x + (b + r)*y)*(2*a*x + (b - r)*y)``."""
        a, b, c = self.a, self.b, self.c
        D = self.discriminant
        if D == 0 or n == 0:
            raise ValueError('%s = %d has infinitely many solutions or none to be listed' % (self, n))
        if a == 0 and c == 0:
            return {(d, n//(b*d)) for d in divisors(n) + [-e for e in divisors(n)] if n % (b*d) == 0}
        if a == 0:
            return {(y, x) for x, y in BinaryQuadraticForm(c, b, a)._split_representations(n)}
        r = isqrt(D)
        N = 4*a*n
        result: set[Vector2] = set()
        for u in divisors(N) + [-e for e in divisors(N)]:
            v = N//u
            if (u - v) % (2*r):
                continue
            y = (u - v)//(2*r)
            num = u - (b + r)*y
            if num % (2*a) == 0:
                x = num//(2*a)
                if self(x, y) == n:
                    result.add((x, y))
        return result


def reduced_forms(D: int, primitive: bool = True) -> list[BinaryQuadraticForm]:
    """The reduced forms of discriminant ``D`` (primitive ones only with
    ``primitive``): positive definite for ``D < 0``, one in each class;
    every reduced form for a nonsquare ``D > 0``, a cycle of them in each
    class.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import reduced_forms
    >>> reduced_forms(-23)
    [BinaryQuadraticForm(a=1, b=1, c=6), BinaryQuadraticForm(a=2, b=-1, c=3), BinaryQuadraticForm(a=2, b=1, c=3)]
    >>> len(reduced_forms(-12, primitive=False))
    2
    """
    _check_discriminant(D)
    result: list[BinaryQuadraticForm] = []
    if D < 0:
        a = 1
        while 3*a*a <= -D:
            for b in range(-a + 1, a + 1):
                if (b - D) % 2:
                    continue
                num = b*b - D
                if num % (4*a):
                    continue
                c = num//(4*a)
                if c < a or (b < 0 and a == c):
                    continue
                f = BinaryQuadraticForm(a, b, c)
                if not primitive or f.is_primitive:
                    result.append(f)
            a += 1
        return result
    s = isqrt(D)
    for b in range(1, s + 1):
        if (b - D) % 2:
            continue
        product = (b*b - D)//4
        for d in divisors(product):
            for a in (d, -d):
                f = BinaryQuadraticForm(a, b, product//a)
                if f.is_reduced() and (not primitive or f.is_primitive):
                    result.append(f)
    return sorted(result, key=lambda f: (f.a < 0, abs(f.a), f.b, f.c))


def _check_discriminant(D: int) -> None:
    if D % 4 not in (0, 1) or D == 0 or is_square(D):
        raise ValueError('%d is not the discriminant of a form of nonsquare discriminant' % D)


def class_number(D: int, narrow: bool = False) -> int:
    """The number of classes of primitive forms of discriminant ``D``
    (positive definite ones for ``D < 0``): for ``D > 0`` the class number
    of the order of discriminant ``D``, or with ``narrow`` the number of
    proper equivalence classes of forms (the cycles of reduced forms).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import class_number
    >>> [class_number(D) for D in (-3, -4, -15, -20, -23, -47, -163)]
    [1, 1, 2, 2, 3, 5, 1]
    >>> class_number(12), class_number(12, narrow=True), class_number(229)
    (1, 2, 3)
    """
    forms = reduced_forms(D)
    if D < 0:
        return len(forms)
    remaining = set(forms)
    cycles = 0
    while remaining:
        start = next(iter(sorted(remaining, key=lambda f: (f.a, f.b, f.c))))
        cycles += 1
        form = start
        while True:
            remaining.discard(form)
            form = form.rho()[0]
            if form == start:
                break
    if narrow:
        return cycles
    t, u = fundamental_pell4(D, norm=-1)
    return cycles if t*t - D*u*u == -4 else cycles//2


def hurwitz_class_number(N: int) -> Fraction:
    """The Hurwitz class number ``H(N)``: the number of classes of
    positive definite forms (primitive or not) of discriminant ``-N``,
    those of ``a*(x**2 + y**2)`` counted ``1/2`` and those of ``a*(x**2 +
    x*y + y**2)`` counted ``1/3``; 0 when ``-N`` is not a discriminant,
    ``-1/12`` for ``N = 0``.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import hurwitz_class_number
    >>> [str(hurwitz_class_number(N)) for N in (3, 4, 7, 8, 12, 15, 16)]
    ['1/3', '1/2', '1', '1', '4/3', '2', '3/2']
    """
    if N == 0:
        return Fraction(-1, 12)
    if N < 0 or (-N) % 4 not in (0, 1):
        return Fraction(0)
    total = Fraction(0)
    for f in reduced_forms(-N, primitive=False):
        if f.a == f.b == f.c:
            total += Fraction(1, 3)
        elif f.b == 0 and f.a == f.c:
            total += Fraction(1, 2)
        else:
            total += 1
    return total


def _continued_fraction_unit(D: int) -> tuple[int, int]:
    """The first ``(t, u)``, ``u > 0``, with ``t**2 - D*u**2 = +-4`` from
    the continued fraction of ``(D mod 2 + sqrt(D))/2``: the convergent at
    the end of its first period (Robertson's PQa recurrences)."""
    P, Q = D % 2, 2
    s = isqrt(D)
    a_prev, a_cur = 0, 1   # A_{i-2}, A_{i-1}
    b_prev, b_cur = 1, 0   # B_{i-2}, B_{i-1}
    while True:
        a_i = (P + s)//Q
        a_prev, a_cur = a_cur, a_i*a_cur + a_prev
        b_prev, b_cur = b_cur, a_i*b_cur + b_prev
        P = a_i*Q - P
        Q = (D - P*P)//Q
        if Q == 2:
            t = 2*a_cur - (D % 2)*b_cur
            return t, b_cur


def fundamental_pell4(D: int, norm: int = 1) -> tuple[int, int]:
    """The least solution ``t, u > 0`` of ``t**2 - D*u**2 = 4`` for a
    nonsquare discriminant ``D > 0``; with ``norm=-1``, of ``t**2 -
    D*u**2 = -4`` when there is one (the fundamental unit ``(t +
    u*sqrt(D))/2`` of the order has norm ``-1``), else of ``+4``.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import fundamental_pell4
    >>> fundamental_pell4(5), fundamental_pell4(5, norm=-1), fundamental_pell4(12)
    ((3, 1), (1, 1), (4, 1))
    """
    _check_discriminant(D)
    if D < 0:
        raise ValueError('the discriminant must be positive')
    t, u = _continued_fraction_unit(D)
    value = t*t - D*u*u
    assert value in (4, -4), (D, t, u)
    if value == -4 and norm == 1:
        t, u = (t*t + D*u*u)//2, t*u
    assert t*t - D*u*u in (4, -4)
    return t, u


def kronecker_symbol(a: int, n: int) -> int:
    """The Kronecker symbol ``(a/n)``: the Jacobi symbol extended to even
    and negative ``n``.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import kronecker_symbol
    >>> [kronecker_symbol(-4, n) for n in range(1, 8)]
    [1, 0, -1, 0, 1, 0, -1]
    >>> kronecker_symbol(5, 2), kronecker_symbol(-3, -1), kronecker_symbol(3, 0)
    (-1, -1, 0)
    """
    if n == 0:
        return 1 if abs(a) == 1 else 0
    result = 1
    if n < 0:
        n = -n
        if a < 0:
            result = -1
    while n % 2 == 0:
        n //= 2
        if a % 2 == 0:
            return 0
        if a % 8 in (3, 5):
            result = -result
    if n == 1:
        return result
    return result*jacobi_symbol(a, n)


# ---------------------------------------------------------------------------
# sums of squares

def _r2(n: int) -> int:
    result = 4
    for p, e in factorint(n).items():
        if p % 4 == 3:
            if e % 2:
                return 0
        elif p % 4 == 1:
            result *= e + 1
    return result


def squares_r(d: int, n: int) -> int:
    """The number of representations of ``n`` as a sum of ``d`` squares
    of integers, signs and orders counted (Mathematica's ``SquaresR``).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import squares_r
    >>> [squares_r(2, n) for n in range(11)]
    [1, 4, 4, 0, 4, 8, 0, 0, 4, 4, 8]
    >>> [squares_r(3, n) for n in range(1, 9)], squares_r(4, 100), squares_r(8, 3)
    ([6, 12, 8, 6, 24, 24, 0, 12], 744, 448)
    """
    if d < 0:
        raise ValueError('the number of squares must not be negative')
    if n < 0:
        return 0
    if n == 0:
        return 1
    if d == 0:
        return 0
    if d == 1:
        return 2 if is_square(n) else 0
    if d == 2:
        return _r2(n)
    if d == 4:
        return 8*sum(k for k in divisors(n) if k % 4)
    if d == 8:
        return 16*sum((-1)**((n + k) % 2)*k**3 for k in divisors(n))
    return _squares_r_recursive(d, n)


@lru_cache(maxsize=4096)
def _squares_r_recursive(d: int, n: int) -> int:
    total = squares_r(d - 1, n)
    x = 1
    while x*x <= n:
        total += 2*squares_r(d - 1, n - x*x)
        x += 1
    return total


def r2(n: int) -> int:
    """``squares_r(2, n)``: ``4*(d1(n) - d3(n))``, ``dk`` the number of
    divisors ``k`` modulo 4 (Jacobi).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import r2
    >>> r2(25), r2(21), r2(0)
    (12, 0, 1)
    """
    return squares_r(2, n)


def r3(n: int) -> int:
    """``squares_r(3, n)``; 0 exactly for ``n = 4**a*(8*b + 7)`` (Legendre).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import r3
    >>> r3(7), r3(9), r3(28)
    (0, 30, 0)
    """
    return squares_r(3, n)


def r4(n: int) -> int:
    """``squares_r(4, n)``: ``8`` times the sum of the divisors of ``n``
    which 4 does not divide (Jacobi).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import r4
    >>> r4(1), r4(2), r4(8)
    (8, 24, 24)
    """
    return squares_r(4, n)


# ---------------------------------------------------------------------------
# forms over the rationals

def _split(a: int, p: int) -> tuple[int, int]:
    """``(v, u)`` with ``a = p**v*u`` and ``p`` not dividing ``u``."""
    v = 0
    while a % p == 0:
        a //= p
        v += 1
    return v, a


def hilbert_symbol(a: int, b: int, p: int) -> int:
    """The Hilbert symbol ``(a, b)_p`` of nonzero integers at the prime
    ``p``, or at the real place for ``p = 0`` ([Serre]_, Chapter III,
    Theorem 1).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import hilbert_symbol
    >>> hilbert_symbol(-1, -1, 0), hilbert_symbol(-1, -1, 2), hilbert_symbol(-1, -1, 3)
    (-1, -1, 1)
    >>> hilbert_symbol(2, 3, 3), hilbert_symbol(3, 3, 3)
    (-1, -1)
    """
    if a == 0 or b == 0:
        raise ValueError('the Hilbert symbol takes nonzero numbers')
    if p == 0:
        return -1 if a < 0 and b < 0 else 1
    alpha, u = _split(a, p)
    beta, v = _split(b, p)
    if p == 2:
        e = ((u - 1)//2)*((v - 1)//2) + alpha*((v*v - 1)//8) + beta*((u*u - 1)//8)
        return -1 if e % 2 else 1
    result = -1 if alpha*beta % 2 and p % 4 == 3 else 1
    if beta % 2:
        result *= jacobi_symbol(u, p)
    if alpha % 2:
        result *= jacobi_symbol(v, p)
    return result


def is_local_square(a: int, p: int) -> bool:
    """Whether the nonzero integer ``a`` is a square in ``Q_p`` (the
    reals for ``p = 0``).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import is_local_square
    >>> is_local_square(-7, 2), is_local_square(2, 7), is_local_square(3, 7), is_local_square(-1, 0)
    (True, True, False, False)
    """
    if a == 0:
        raise ValueError('0 is not a unit')
    if p == 0:
        return a > 0
    v, u = _split(a, p)
    if v % 2:
        return False
    if p == 2:
        return u % 8 == 1
    return jacobi_symbol(u, p) == 1


def is_locally_isotropic(coefficients: Sequence[int], p: int) -> bool:
    """Whether the diagonal form with these nonzero integer coefficients
    has a nonzero zero over ``Q_p`` (the reals for ``p = 0``)
    ([Serre]_, Chapter IV, Theorem 6).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import is_locally_isotropic
    >>> is_locally_isotropic([1, 1, -3], 3), is_locally_isotropic([1, 1, -3], 2), is_locally_isotropic([1, 1, 1], 0)
    (False, False, False)
    """
    a = list(coefficients)
    if any(c == 0 for c in a):
        raise ValueError('the coefficients must be nonzero')
    n = len(a)
    if p == 0:
        return any(c > 0 for c in a) and any(c < 0 for c in a)
    if n <= 1:
        return False
    d = prod(a)
    if n == 2:
        return is_local_square(-d, p)
    if n >= 5:
        return True
    e = 1
    for i in range(n):
        for j in range(i + 1, n):
            e *= hilbert_symbol(a[i], a[j], p)
    if n == 3:
        return hilbert_symbol(-1, -d, p) == e
    return not is_local_square(d, p) or e == hilbert_symbol(-1, -1, p)


def _squarefree_part(n: int) -> int:
    sign = -1 if n < 0 else 1
    result = 1
    for p, e in factorint(abs(n)).items():
        if e % 2:
            result *= p
    return sign*result


def anisotropic_place(coefficients: Sequence[int]) -> Optional[int]:
    """A place where the diagonal form with these nonzero integer
    coefficients has no nonzero zero (``0`` for the reals, a prime), or
    ``None`` when it has a nonzero rational zero (Hasse–Minkowski).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import anisotropic_place
    >>> anisotropic_place([1, 1, -3]), anisotropic_place([1, 1, -2]), anisotropic_place([1, 1, 1, 1])
    (2, None, 0)
    >>> anisotropic_place([1, 1, -3, -3]), anisotropic_place([1, 2, 3, -5, 7])
    (2, None)
    """
    a = [_squarefree_part(c) for c in coefficients]
    if any(c == 0 for c in a):
        raise ValueError('the coefficients must be nonzero')
    n = len(a)
    if not is_locally_isotropic(a, 0):
        return 0
    if n == 2:
        d = -a[0]*a[1]
        if is_square(d):
            return None
        return max(p for p, e in factorint(_squarefree_part(d)).items() if e % 2 and p > 0) \
            if _squarefree_part(d) > 1 else 2
    if n >= 5:
        return None
    primes = sorted({2} | {p for c in a for p in factorint(abs(c)) if p > 1})
    for p in primes:
        if not is_locally_isotropic(a, p):
            return p
    return None


def is_isotropic(coefficients: Sequence[int]) -> bool:
    """Whether the diagonal form with these nonzero integer coefficients
    has a nonzero rational zero.

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import is_isotropic
    >>> is_isotropic([1, 1, -2]), is_isotropic([1, 1, -3])
    (True, False)
    """
    return anisotropic_place(coefficients) is None


def rational_diagonalization(gram: Sequence[Sequence[Fraction]]) -> tuple[list[Fraction], list[list[Fraction]]]:
    """The diagonal ``d`` and a matrix ``T`` (rows) of determinant
    ``+-1`` with ``T^t*G*T = diag(d)`` for a symmetric rational matrix
    ``G``: the form ``x^t*G*x`` is ``sum(d_i*w_i**2)`` for ``x = T*w``.

    Examples
    ========

    >>> from fractions import Fraction
    >>> from sympy_extras.ntheory.quadratic_forms import rational_diagonalization
    >>> d, T = rational_diagonalization([[Fraction(0), Fraction(1)], [Fraction(1), Fraction(0)]])
    >>> [str(c) for c in d]
    ['2', '-1/2']
    """
    n = len(gram)
    M = [[Fraction(gram[i][j]) for j in range(n)] for i in range(n)]
    T = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]

    def add_column(source: int, target: int, factor: Fraction) -> None:
        for row in M:
            row[target] += factor*row[source]
        for j in range(n):
            M[target][j] += factor*M[source][j]
        for row in T:
            row[target] += factor*row[source]

    for i in range(n):
        if M[i][i] == 0:
            for j in range(i + 1, n):
                if M[i][j] != 0:
                    # x^t G x at e_i + t*e_j is t*(2*G_ij + t*G_jj), not 0 for one of t = 1, -1
                    add_column(j, i, Fraction(1 if 2*M[i][j] + M[j][j] != 0 else -1))
                    break
        if M[i][i] == 0:
            continue
        for j in range(i + 1, n):
            if M[i][j] != 0:
                add_column(i, j, -M[i][j]/M[i][i])
    return [M[i][i] for i in range(n)], T


def _integral_diagonal(diagonal: Sequence[Fraction]) -> list[int]:
    """The integers ``num*den`` in the square classes of the entries."""
    return [d.numerator*d.denominator for d in diagonal]


def form_anisotropic_place(gram: Sequence[Sequence[Fraction]]) -> Optional[int]:
    """:func:`anisotropic_place` of the form ``x^t*G*x`` of a symmetric
    rational matrix; ``None`` (isotropic) for a degenerate one.

    Examples
    ========

    >>> from fractions import Fraction as F
    >>> from sympy_extras.ntheory.quadratic_forms import form_anisotropic_place
    >>> form_anisotropic_place([[F(1), F(0), F(0)], [F(0), F(1), F(0)], [F(0), F(0), F(-3)]])
    2
    """
    diagonal, _ = rational_diagonalization(gram)
    if any(d == 0 for d in diagonal):
        return None
    return anisotropic_place(_integral_diagonal(diagonal))


def represents_rationally(gram: Sequence[Sequence[Fraction]], m: Fraction) -> Optional[int]:
    """``None`` when ``x^t*G*x = m`` has a rational solution (other than 0
    for ``m = 0``), else a place where it has none.

    Examples
    ========

    >>> from fractions import Fraction as F
    >>> from sympy_extras.ntheory.quadratic_forms import represents_rationally
    >>> I3 = [[F(int(i == j)) for j in range(3)] for i in range(3)]
    >>> represents_rationally(I3, F(7)), represents_rationally(I3, F(14)), represents_rationally(I3, F(-1))
    (2, None, 0)
    """
    if m == 0:
        return form_anisotropic_place(gram)
    diagonal, _ = rational_diagonalization(gram)
    # the kernel of a degenerate form adds nothing: its nondegenerate part has to represent m
    nonzero = [d for d in diagonal if d != 0]
    if not nonzero:
        return 0
    return anisotropic_place(_integral_diagonal(nonzero + [-m]))


# ---------------------------------------------------------------------------
# x**2 - D*y**2 = N

class _PrincipalCycle:
    """One period of the continued fraction of ``sqrt(D)``: the states
    ``(P_k, Q_k)``, ``k = 1, ..., l``, of the complete quotients ``(P_k +
    sqrt(D))/Q_k`` (``Q_l = 1``), the partial quotients ``a_0, ..., a_l``
    and the position of each state."""

    def __init__(self, D: int) -> None:
        s = isqrt(D)
        quotients = [s]
        states: list[tuple[int, int]] = []
        P, Q = s, D - s*s
        while True:
            states.append((P, Q))
            a = (P + s)//Q
            quotients.append(a)
            if Q == 1:
                break
            P = a*Q - P
            Q = (D - P*P)//Q
        self.root: Final[int] = s
        self.quotients: Final[list[int]] = quotients
        self.states: Final[list[tuple[int, int]]] = states
        self.length: Final[int] = len(states)
        self.position: Final[dict[tuple[int, int], int]] = {state: k + 1 for k, state in enumerate(states)}

    def quotient(self, k: int) -> int:
        """The partial quotient at the index ``k >= 1`` (periodic)."""
        return self.quotients[(k - 1) % self.length + 1]


@lru_cache(maxsize=8)
def _principal_cycle(D: int) -> _PrincipalCycle:
    return _PrincipalCycle(D)


def _quotient_matrix(quotients: Sequence[int], lo: int, hi: int) -> Matrix2:
    """The product of the matrices ``((a, 1), (1, 0))`` of
    ``quotients[lo:hi]``: ``(A_i, A_(i-1), B_i, B_(i-1))`` for the
    convergents ``A/B`` of the partial quotients ``a_0, ..., a_i``."""
    if hi - lo == 0:
        return IDENTITY
    if hi - lo == 1:
        return quotients[lo], 1, 1, 0
    middle = (lo + hi)//2
    return _matmul(_quotient_matrix(quotients, lo, middle), _quotient_matrix(quotients, middle, hi))


def _square_factor(n: int) -> int:
    f = 1
    for p, e in factorint(abs(n)).items():
        f *= p**(e//2)
    return f


def _first_unit_index(D: int, z: int, m: int, cycle: _PrincipalCycle) -> Optional[tuple[list[int], int]]:
    """The partial quotients ``a_0, ..., a_(i-1)`` and the first index
    ``i >= 1`` with ``|Q_i| = 1`` of the continued fraction of ``(z +
    sqrt(D))/m`` (``m > 0`` dividing ``D - z**2``), or ``None`` when
    ``|Q_i| = 1`` never occurs. The expansion reaches a reduced state
    (``0 < P < sqrt(D) < P + Q``, ``Q < P + sqrt(D)``) after finitely many
    steps and is purely periodic from there; ``|Q_i| = 1`` occurs exactly
    when that state is in the principal cycle, and then within one period."""
    s = cycle.root
    P, Q = z, m
    quotients: list[int] = []
    i = 0
    while True:
        if i >= 1 and abs(Q) == 1:
            return quotients, i
        if Q > 0 and 0 < P <= s and Q > s - P and Q <= s + P:
            j = cycle.position.get((P, Q))
            if j is None:
                return None
            steps = cycle.length - j if j < cycle.length else cycle.length
            quotients.extend(cycle.quotient(j + t) for t in range(steps))
            return quotients, i + steps
        # the floor of (P + sqrt(D))/Q; sqrt(D) is irrational
        a = (P + s)//Q if Q > 0 else -((P + s)//(-Q)) - 1
        quotients.append(a)
        P = a*Q - P
        Q = (D - P*P)//Q
        i += 1


# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN (D > 0 not a square, N != 0)
def pell_fundamental_solutions(D: int, N: int) -> list[tuple[int, int]]:
    """The fundamental solutions of ``x**2 - D*y**2 = N`` for ``D > 0`` not
    a square and ``N != 0``, one in each class, in the order of SymPy's
    ``diop_DN``: every solution is one of them, or its negative, times a
    power of the least solution of ``x**2 - D*y**2 = 1``. One may be the
    negative of SymPy's (see the module docstring).

    Examples
    ========

    >>> from sympy_extras.ntheory.quadratic_forms import pell_fundamental_solutions
    >>> pell_fundamental_solutions(13, -4), pell_fundamental_solutions(61, 1)
    ([(3, 1), (393, 109), (36, 10)], [(1766319049, 226153980)])
    >>> pell_fundamental_solutions(10**10 + 19, -3003)
    []
    """
    if D <= 0 or is_square(D) or N == 0:
        raise ValueError('D must be positive and not a square, N not 0')
    cycle = _principal_cycle(D)
    length = cycle.length
    if 1 < N*N < D:
        F = {N//(f*f): f for f in divisors(_square_factor(N))}
        steps = length if length % 2 == 0 else 2*length
        # A_k**2 - D*B_k**2 = (-1)**(k + 1)*Q_(k+1)
        found = [k for k in range(steps) if (-1)**((k + 1) % 2)*cycle.states[k % length][1] in F]
        solutions: list[tuple[int, int]] = []
        quotients = [cycle.quotients[0]] + [cycle.quotient(k) for k in range(1, max(found, default=0) + 1)]
        matrix, done = IDENTITY, 0
        for k in found:
            matrix = _matmul(matrix, _quotient_matrix(quotients, done, k + 1))
            done = k + 1
            A, B = matrix[0], matrix[2]
            f = F[A*A - D*B*B]
            solutions.append((f*A, f*B))
        return solutions
    if abs(N) == 1:
        M = _quotient_matrix(cycle.quotients, 0, length)
        G, B = M[0], M[2]
        if length % 2 == 0:
            return [(G, B)] if N == 1 else []
        if N == -1:
            return [(G, B)]
        return [(G*G + D*B*B, 2*G*B)]
    result: list[tuple[int, int]] = []
    for f in divisors(_square_factor(N)):
        m = N//(f*f)
        am = abs(m)
        for root in sqrt_mod_all(D, am):
            z = root % am
            z = z if z <= am//2 else z - am
            hit = _first_unit_index(D, z, am, cycle)
            if hit is None:
                continue
            quotients, i = hit
            M = _quotient_matrix(quotients, 0, i)
            A, B = M[0], M[2]
            G = am*A - z*B
            if G*G - D*B*B == m:
                result.append((f*G, f*B))
            else:
                minus = pell_fundamental_solutions(D, -1)
                if minus:
                    u, v = minus[0]
                    result.append((f*(G*u + B*D*v), f*(G*v + B*u)))
    return result
