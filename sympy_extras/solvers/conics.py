"""Integer points of the cones ``Q(x, y, z) = 0`` of ternary quadratic
forms with integer coefficients.

The solutions of ``Q = 0`` over the integers are the multiples of the
primitive ones, which are the rational points of a conic. A form of
nonzero determinant has the zero solution only, or infinitely many
solutions: the lines through one point ``P`` meet the conic in one other
point each, so the points are the values of three quadratic forms ``F(p,
q)`` with integer coefficients at the coprime pairs ``(p, q)``, divided by
the greatest common divisor of the three values.

That divisor is not constant (it is 1 or 2 for ``x**2 + y**2 = z**2``),
and ``k*F(p, q)`` alone would miss solutions. It divides the largest
elementary divisor of the matrix of the coefficients of ``F``, and it
depends on the class of ``(p : q)`` modulo that number only. The pairs of
one class modulo a value ``c`` of the divisor are a lattice of index ``c``;
on a basis of it ``F/c`` has integer coefficients again. The solutions are
so a finite union of families ``k*F_i(p, q)``, each valid for *every*
integers ``k, p, q``.

The first point is found by Legendre's normal form ``a*x**2 + b*y**2 +
c*z**2`` (``a, b, c`` squarefree and coprime in pairs) and Holzer's bounds
``x**2 <= |b*c|, y**2 <= |a*c|, z**2 <= |a*b|``: the search is finite and
also proves that there is none. When the search is too long, the Hilbert
symbols decide whether there is a zero (Hasse–Minkowski,
:func:`~sympy_extras.ntheory.quadratic_forms.is_isotropic`) and Lagrange's
descent with Gaussian lattice reduction finds one [CR]_, ported from
SymPy's ``descent`` (``sympy.solvers.diophantine.diophantine``).

References
==========

.. [CR] J. E. Cremona, D. Rusin, *Efficient solution of rational conics*,
   Mathematics of Computation 72 (2003), pp. 1417-1441.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py (descent, gaussian_reduce) (SymPy 1.14.0)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: typed, on Python integers, None when the descent fails; the rest of the module is original code.
# ---------------------------------------------------------------------
from __future__ import annotations

import math
from fractions import Fraction
from typing import Final, Optional

from sympy_extras.core.intfunc import igcdex
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.ntheory.quadratic_forms import is_isotropic
from sympy_extras.ntheory.residue_ntheory import sqrt_mod

__all__ = ['TernaryForm', 'Vector', 'BinaryForm', 'Family', 'cone_point', 'cone_families']

#: the coefficients of ``x**2, y**2, z**2, x*y, x*z, y*z``
TernaryForm = tuple[int, int, int, int, int, int]
Vector = tuple[int, int, int]
#: the coefficients of ``p**2, p*q, q**2``
BinaryForm = tuple[int, int, int]
#: the coordinates ``x, y, z`` as forms in ``p, q``
Family = tuple[BinaryForm, BinaryForm, BinaryForm]
_Fractions = tuple[Fraction, Fraction, Fraction]

#: the largest number of pairs tried in the search of a point
_SEARCH: Final = 1000000
#: the largest coefficient which is factored
_FACTORED: Final = 10**24
#: the largest elementary divisor whose classes are listed
_CLASSES: Final = 5000


def _value(form: TernaryForm, v: Vector) -> int:
    a, b, c, d, e, f = form
    x, y, z = v
    return a*x*x + b*y*y + c*z*z + d*x*y + e*x*z + f*y*z


def _determinant(form: TernaryForm) -> int:
    """Four times the determinant of the symmetric matrix of the form."""
    a, b, c, d, e, f = form
    return 4*a*b*c + d*e*f - a*f*f - b*e*e - c*d*d


def _primitive(v: _Fractions) -> Vector:
    scale = math.lcm(*[x.denominator for x in v])
    x, y, z = (int(c*scale) for c in v)
    content = math.gcd(x, y, z)
    return x//content, y//content, z//content


def _diagonal(form: TernaryForm) -> tuple[_Fractions, tuple[_Fractions, _Fractions, _Fractions]]:
    """The diagonal form ``d`` and the rows of a matrix ``T`` with ``Q(T*w)
    = d1*w1**2 + d2*w2**2 + d3*w3**2`` (congruences on the symmetric
    matrix)."""
    a, b, c, d, e, f = (Fraction(u) for u in form)
    M = [[a, d/2, e/2], [d/2, b, f/2], [e/2, f/2, c]]
    T = [[Fraction(int(i == j)) for j in range(3)] for i in range(3)]

    def add_column(source: int, target: int, factor: Fraction) -> None:
        for row in M:
            row[target] += factor*row[source]
        for j in range(3):
            M[target][j] += factor*M[source][j]
        for row in T:
            row[target] += factor*row[source]

    for i in range(3):
        if M[i][i] == 0:
            for j in range(i + 1, 3):
                if M[i][j] != 0:
                    # Q(e_i + t*e_j) = t*(2*M[i][j] + t*M[j][j]) is not 0 for one of t = 1, -1
                    add_column(j, i, Fraction(1 if 2*M[i][j] + M[j][j] != 0 else -1))
                    break
        if M[i][i] == 0:
            continue
        for j in range(i + 1, 3):
            add_column(i, j, -M[i][j]/M[i][i])
    return ((M[0][0], M[1][1], M[2][2]),
            ((T[0][0], T[0][1], T[0][2]), (T[1][0], T[1][1], T[1][2]), (T[2][0], T[2][1], T[2][2])))


def _squarefree(n: int) -> tuple[int, int]:
    """``(m, s)`` with ``n = m*s**2`` and ``m`` squarefree."""
    s = 1
    for prime, exponent in factorint(abs(n)).items():
        s *= prime**(exponent//2)
    return n//(s*s), s


#: the deepest recursion of the descent
_DESCENT_DEPTH: Final = 400


# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:gaussian_reduce
def _gaussian_reduce(w: int, a: int, b: int) -> tuple[int, int]:
    """A short solution ``(x, z)`` of ``x**2 = a*z**2`` modulo ``b`` (``w**2
    = a`` modulo ``b``): the shortest vector of the lattice of the
    solutions for the norm ``x**2 + |a|*z**2`` (Gauss' reduction)."""
    a = abs(a)

    def dot(u: tuple[int, int], v: tuple[int, int]) -> int:
        return u[0]*v[0] + a*u[1]*v[1]

    u = (b, 0)
    v = (w, 1) if b*w >= 0 else (-w, -1)
    if b**2 < w**2 + a:
        u, v = v, u
    while True:
        dv = dot(v, v)
        if dot(u, u) <= dv:
            break
        k = dot(u, v)//dv
        u, v = v, (u[0] - k*v[0], u[1] - k*v[1])
    c = (v[0] - u[0], v[1] - u[1])
    if dot(c, c) <= dot(u, u) <= 2*dot(u, v):
        return c
    return u


# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:descent
def _descent(A: int, B: int, depth: int = 0) -> Optional[Vector]:
    """A nonzero ``(x, y, z)`` with ``x**2 = A*y**2 + B*z**2`` for
    squarefree ``A``, ``B`` for which one exists (Lagrange's descent);
    ``None`` when a step fails."""
    if depth > _DESCENT_DEPTH:
        return None
    if abs(A) > abs(B):
        swapped = _descent(B, A, depth + 1)
        if swapped is None:
            return None
        return swapped[0], swapped[2], swapped[1]
    if B == 1:
        return 1, 0, 1
    if A == 1:
        return 1, 1, 0
    if B == -A:
        return 0, 1, 1
    if B == A:
        found = _descent(-1, A, depth + 1)
        if found is None:
            return None
        x, z, y = found
        return A*y, z, x
    w = sqrt_mod(A, abs(B))
    if w is None:
        return None
    x0, z0 = _gaussian_reduce(w, A, B)
    t = (x0**2 - A*z0**2)//B
    if t == 0:
        return None
    t1, t2 = _squarefree(t)
    found = _descent(A, t1, depth + 1)
    if found is None:
        return None
    x1, z1, y1 = found
    x, y, z = x0*x1 + A*z0*z1, z0*x1 + x0*z1, t1*t2*y1
    g = math.gcd(x, y, z)
    if g == 0:
        return None
    return x//g, y//g, z//g


def _descended(a: tuple[int, int, int], factor: list[Fraction]) -> tuple[bool, Optional[_Fractions]]:
    """The zeros of ``a[0]*x**2 + a[1]*y**2 + a[2]*z**2`` (squarefree,
    coprime in pairs, not all of one sign) decided by the Hilbert symbols,
    and one found by the descent on ``(a[2]*z)**2 = -a[0]*a[2]*x**2 -
    a[1]*a[2]*y**2``; multiplied by ``factor``."""
    if not is_isotropic(list(a)):
        return True, None
    found = _descent(-a[0]*a[2], -a[1]*a[2])
    if found is None:
        return False, None
    X, Y, Z = found
    x, y, z = a[2]*Y, a[2]*Z, X
    if (x, y, z) == (0, 0, 0) or a[0]*x*x + a[1]*y*y + a[2]*z*z != 0:
        return False, None
    return True, (factor[0]*x, factor[1]*y, factor[2]*z)


def _diagonal_point(diagonal: _Fractions) -> tuple[bool, Optional[_Fractions]]:
    """Whether the zeros of the diagonal form are decided, and a nonzero
    one, if any."""
    scale = math.lcm(*[d.denominator for d in diagonal])
    a = [int(d*scale) for d in diagonal]
    if any(abs(c) > _FACTORED for c in a):
        return False, None
    # a zero v of the form with the coefficients a gives the zero factor*v of the first one
    factor = [Fraction(1)]*3
    while True:
        content = math.gcd(*a)
        a = [c//content for c in a]
        for i in range(3):
            a[i], s = _squarefree(a[i])
            factor[i] /= s
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            common = math.gcd(a[i], a[j])
            if common > 1:
                a[i], a[j], a[k] = a[i]//common, a[j]//common, a[k]*common
                factor[k] *= common
                break
        else:
            break
    if all(c > 0 for c in a) or all(c < 0 for c in a):
        return True, None
    bounds = [math.isqrt(abs(a[(i + 1) % 3]*a[(i + 2) % 3])) for i in range(3)]
    k = max(range(3), key=lambda i: bounds[i])
    i, j = (k + 1) % 3, (k + 2) % 3
    if (bounds[i] + 1)*(bounds[j] + 1) > _SEARCH:
        # sympy/sympy#32050 VI10: x**2 + y**2 = (1 + 10**-14)*z**2 was undecided
        return _descended((a[0], a[1], a[2]), factor)
    for u in range(bounds[i] + 1):
        for v in range(bounds[j] + 1):
            square, remainder = divmod(-(a[i]*u*u + a[j]*v*v), a[k])
            if remainder != 0 or square < 0 or (u == 0 and v == 0):
                continue
            w = math.isqrt(square)
            if w*w == square:
                found = [Fraction(0)]*3
                found[i], found[j], found[k] = factor[i]*u, factor[j]*v, factor[k]*w
                return True, (found[0], found[1], found[2])
    return True, None


def cone_point(form: TernaryForm) -> tuple[bool, Optional[Vector]]:
    """Whether the zeros of a form of nonzero determinant are decided, and
    a primitive one: ``(True, None)`` when 0 is the only one;
    ``ValueError`` for a form of determinant 0 (a pair of lines or a
    double line, whose zeros are not those of a conic: its kernel is a
    zero, a singular point).

    Examples
    ========

    >>> from sympy_extras.solvers.conics import cone_point
    >>> cone_point((2, 1, -2, 0, 0, 0)), cone_point((1, 1, -3, 0, 0, 0))
    ((True, (1, 0, 1)), (True, None))
    """
    if _determinant(form) == 0:
        # sympy/sympy#32050 VI14: the diagonalisation divided by zero (ZeroDivisionError)
        raise ValueError('the form %s has determinant 0' % (form,))
    diagonal, T = _diagonal(form)
    decided, w = _diagonal_point(diagonal)
    if w is None:
        return decided, None
    x, y, z = (sum((t*u for t, u in zip(row, w)), Fraction(0)) for row in T)
    point = _primitive((x, y, z))
    assert _value(form, point) == 0
    return True, point


def _lines(form: TernaryForm, point: Vector) -> Family:
    """The second point ``Q(D)*P - B(P, D)*D`` of the line through ``P``
    with the direction ``D = p*U + q*V``, ``B(P, D) = Q(P + D) - Q(P) -
    Q(D)``."""
    a, b, c, d, e, f = form
    x, y, z = point
    gradient = (2*a*x + d*y + e*z, d*x + 2*b*y + f*z, e*x + f*y + 2*c*z)
    # U, V: the unit vectors other than one in the direction of a nonzero coordinate of P
    skipped = max(i for i in range(3) if point[i] != 0)
    i, j = (n for n in range(3) if n != skipped)
    mixed = {(0, 1): d, (0, 2): e, (1, 2): f}[(i, j)]
    squares = (form[i], mixed, form[j])

    def coordinate(n: int) -> BinaryForm:
        s, t, u = (point[n]*c_ for c_ in squares)
        if n == i:
            return s - gradient[i], t - gradient[j], u
        if n == j:
            return s, t - gradient[i], u - gradient[j]
        return s, t, u

    return _divided((coordinate(0), coordinate(1), coordinate(2)))


def _divided(family: Family) -> Family:
    content = math.gcd(*[c for g in family for c in g])

    def divide(g: BinaryForm) -> BinaryForm:
        return g[0]//content, g[1]//content, g[2]//content

    return divide(family[0]), divide(family[1]), divide(family[2])


def _at(g: BinaryForm, p: int, q: int) -> int:
    return g[0]*p*p + g[1]*p*q + g[2]*q*q


def _substituted(family: Family, m: tuple[int, int, int, int]) -> Family:
    """The forms at ``(m1*p + m2*q, m3*p + m4*q)``."""
    s, t, u, v = m

    def substitute(g: BinaryForm) -> BinaryForm:
        a, b, c = g
        return (_at(g, s, u), 2*a*s*t + b*(s*v + t*u) + 2*c*u*v, _at(g, t, v))

    return substitute(family[0]), substitute(family[1]), substitute(family[2])


def _measure(family: Family) -> tuple[int, int, list[int], list[int]]:
    """What is made small by the choice of the basis: the coefficients,
    then their negative signs, the last coordinate first."""
    entries = [c for g in reversed(family) for c in g]
    return sum(abs(c) for c in entries), sum(c < 0 for c in entries), [abs(c) for c in entries], [-c for c in entries]


#: the steps between the bases of a lattice
_STEPS: Final[tuple[tuple[int, int, int, int], ...]] = (
    (1, 1, 0, 1), (1, -1, 0, 1), (1, 0, 1, 1), (1, 0, -1, 1), (0, 1, 1, 0), (1, 0, 0, -1))


def _reduced(family: Family) -> Family:
    """The same family on a basis with small coefficients, up to the sign
    (the one of ``k``)."""
    best = family
    while True:
        x, y, z = best
        negated: Family = ((-x[0], -x[1], -x[2]), (-y[0], -y[1], -y[2]), (-z[0], -z[1], -z[2]))
        smaller = min([negated] + [_substituted(best, step) for step in _STEPS], key=_measure)
        if _measure(smaller) >= _measure(best):
            return best
        best = smaller


def _elementary_divisor(family: Family) -> int:
    """The largest elementary divisor of the matrix of the coefficients:
    the determinant over the gcd of the minors of order 2."""
    minors: list[int] = []
    for r in range(3):
        for s in range(r + 1, 3):
            for i in range(3):
                for j in range(i + 1, 3):
                    minors.append(family[r][i]*family[s][j] - family[r][j]*family[s][i])
    x, y, z = family
    determinant = (x[0]*(y[1]*z[2] - y[2]*z[1]) - x[1]*(y[0]*z[2] - y[2]*z[0]) + x[2]*(y[0]*z[1] - y[1]*z[0]))
    return abs(determinant)//math.gcd(*minors)


def _lattice(p: int, q: int, c: int) -> tuple[int, int, int, int]:
    """A basis (in Hermite's form) of the pairs which are multiples of
    ``(p, q)`` modulo ``c``, as the matrix of :func:`_substituted`."""
    s, _, g = igcdex(p, c)
    rest = c//g
    return g, 0, (s*q) % rest, rest


def _classes(family: Family, prime: int, exponent: int) -> set[tuple[int, int, int]]:
    """The classes ``(p : q)`` modulo ``prime**v`` on which ``prime**v``,
    ``v >= 1``, is the part of ``prime`` in the gcd of the values, as
    ``(prime**v, p, q)``: the gcd depends on the class modulo
    ``prime**exponent`` only."""
    modulus = prime**exponent
    found: set[tuple[int, int, int]] = set()
    pairs = [(1, q) for q in range(modulus)] + [(p, 1) for p in range(0, modulus, prime)]
    for p, q in pairs:
        content = math.gcd(modulus, *[_at(g, p, q) for g in family])
        if content > 1:
            found.add((content, p % content, q % content))
    return found


def _crt(first: tuple[int, int, int], second: tuple[int, int, int]) -> tuple[int, int, int]:
    """The class modulo the product of two coprime moduli."""
    m, p, q = first
    n, r, s = second
    u, v, _ = igcdex(m, n)
    mn = m*n
    return mn, (p*v*n + r*u*m) % mn, (q*v*n + s*u*m) % mn


def _small_point(form: TernaryForm) -> Optional[Vector]:
    """A primitive zero with small coordinates, by a short search."""
    bound = 12
    best: Optional[Vector] = None
    for x in range(bound + 1):
        for y in range(-bound, bound + 1):
            for z in range(-bound, bound + 1):
                v = (x, y, z)
                if v != (0, 0, 0) and math.gcd(x, y, z) == 1 and _value(form, v) == 0:
                    if best is None or sum(map(abs, v)) < sum(map(abs, best)):
                        best = v
    return best


def cone_families(form: TernaryForm) -> Optional[list[Family]]:
    """The integer zeros of a ternary quadratic form as the union of the
    families ``k*(X(p, q), Y(p, q), Z(p, q))`` over all the integers ``k,
    p, q``; the empty list when 0 is the only zero, ``None`` for a form of
    determinant 0 (a pair of planes or a line) and for coefficients too
    large for the search.

    Examples
    ========

    The solutions of ``2*x**2 + y**2 = 2*z**2`` are ``k*(p**2 - 2*q**2,
    4*p*q, p**2 + 2*q**2)`` and the same with ``-x``:

    >>> from sympy_extras.solvers.conics import cone_families
    >>> for family in cone_families((2, 1, -2, 0, 0, 0)):
    ...     print(family)
    ((1, 0, -2), (0, 4, 0), (1, 0, 2))
    ((-1, 0, 2), (0, 4, 0), (1, 0, 2))
    """
    if _determinant(form) == 0:
        return None
    point = _small_point(form)
    if point is None:
        decided, point = cone_point(form)
        if not decided:
            return None
        if point is None:
            return []
    family = _lines(form, point)
    divisor = _elementary_divisor(family)
    if divisor > _FACTORED:
        return None
    # the gcd of the values divides the divisor, its part of each prime depends on the class of (p : q)
    # modulo the power of the prime only: a family for each choice, at each prime, of no restriction or
    # of one class where the prime divides the gcd (the union covers every primitive zero once divided)
    choices: list[tuple[int, int, int]] = [(1, 0, 0)]
    for prime, exponent in factorint(divisor).items():
        if prime**exponent > _CLASSES:
            return None
        options = [(1, 0, 0)] + sorted(_classes(family, prime, exponent))
        choices = [_crt(c, o) for c in choices for o in options]
        if len(choices) > 64:
            return None
    families = {_canonical(_reduced(_divided(_substituted(family, _lattice(p, q, c) if c > 1 else (1, 0, 0, 1)))))
                for c, p, q in choices}
    return sorted(families, key=_measure)


def _canonical(family: Family) -> Family:
    """One of the families with the same values up to the sign: ``p`` and
    ``q`` exchanged, ``q`` negated, all negated (the sign of ``k``)."""
    variants: list[Family] = []
    for swap in (False, True):
        for flip in (1, -1):
            for sign in (1, -1):
                forms = [(g[2], g[1], g[0]) if swap else g for g in family]
                x, y, z = [(sign*a, sign*flip*b, sign*c) for a, b, c in forms]
                variants.append((x, y, z))
    return min(variants, key=_measure)
