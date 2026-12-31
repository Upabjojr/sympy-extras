r"""Algebraic number fields $\mathbb{Q}(\alpha)$ as coefficient domains:
elements are polynomials in $\alpha$ with rational coefficients of degree
below that of the minimal polynomial (dense lists, highest degree first),
reduced after every product; inverses come from the extended Euclidean
algorithm against the minimal polynomial.

A product and an inverse are computed over the integers, the elements
taken over a common denominator and the minimal polynomial with integer
coefficients: the product by pseudo-division, the inverse by the
subresultant remainder sequence (Cohen, Section 3.3) with the cofactor of
the element. Only the coefficients of the result are reduced to lowest
terms: ``n`` greatest common divisors for a field of degree ``n``, not
the ``n**2`` of a product of polynomials with fractions.

Examples
========

>>> from fractions import Fraction
>>> from sympy_extras.core import sqrt, Integer
>>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
>>> K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
>>> K
QQ<sqrt(2)>
>>> a = K.from_expr(1 + sqrt(Integer(2)))
>>> a, K.mul(a, a), K.invert(a)
([Fraction(1, 1), Fraction(1, 1)], [Fraction(2, 1), Fraction(3, 1)], [Fraction(1, 1), Fraction(-1, 1)])
>>> K.to_expr(K.invert(a))
-1 + sqrt(2)
>>> K.norm(a), K.minimal_polynomial(a)
(Fraction(-1, 1), [Fraction(1, 1), Fraction(-2, 1), Fraction(-1, 1)])

References
==========

.. [1] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer, 1993, Section 4.2 (representation of algebraic numbers
       and their arithmetic).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Symbol

from .. import densearith, densebasic, densetools, euclidtools, sqfreetools
from .domain import Domain, U
from .integerring import ZZ, IntegerRing
from .rationalfield import QQ, RationalField

__all__ = ['AlgebraicField']


def _cleared(a: list[Fraction]) -> tuple[list[int], int]:
    """``a`` as integers over a common denominator."""
    denominator = lcm(*[c.denominator for c in a])
    return [c.numerator*(denominator//c.denominator) for c in a], denominator


def _stripped(f: list[int]) -> list[int]:
    for i, c in enumerate(f):
        if c:
            return f[i:] if i else f
    return []


def _divided(f: list[int], m: list[int]) -> tuple[list[int], list[int], int]:
    """``q``, ``r`` and ``e`` with ``lc(m)**e f = q m + r``, ``deg r <
    deg m`` and ``e = max(deg f - deg m + 1, 0)``."""
    steps, n, lead = len(f) - len(m) + 1, len(m), m[0]
    if steps <= 0:
        return [], f, 0
    quotient: list[int] = []
    rest = list(f)
    for i in range(steps):
        c = rest[i]
        if lead != 1:
            quotient = [lead*v for v in quotient]
            for j in range(i + 1, len(rest)):
                rest[j] *= lead
        quotient.append(c)
        if c:
            for j in range(1, n):
                rest[i + j] -= c*m[j]
    return _stripped(quotient), _stripped(rest[steps:]), steps


def _packed(f: list[list[int]], width: int, size: int) -> int:
    """The integer `\\sum_{j, i} c_{j,i} 2^{8 s (j w + i)}` of the integer
    coordinates `c_{j,i}` of `\\alpha^i` (each coordinate list highest
    degree first) in the coefficient at position `j` of ``f``: `s` =
    ``size`` bytes per slot, `w` = ``width`` slots per position."""
    positive = bytearray(size * width * len(f))
    negative = bytearray(size * width * len(f))
    for j, c in enumerate(f):
        base = j * width
        for i, v in enumerate(reversed(c)):
            if v:
                offset = (base + i) * size
                if v > 0:
                    positive[offset:offset + size] = v.to_bytes(size, 'little')
                else:
                    negative[offset:offset + size] = (-v).to_bytes(size, 'little')
    return int.from_bytes(positive, 'little') - int.from_bytes(negative, 'little')


def kronecker_product(f: list[list[int]], g: list[list[int]], k: int, count: int) -> list[list[int]]:
    r"""The first ``count`` coefficients of the product of two polynomials
    over $\mathbb{Z}[\alpha]$, $\alpha$ of degree ``k``, unreduced: each
    coefficient the list of its integer coordinates (highest degree
    first, at most ``k`` of them in the factors, `2k - 1` in the product),
    the positions of the polynomials in any order shared by both.

    Kronecker's substitution: both polynomials packed into integers, slots
    of `8 s` bits for the positions and the powers of $\alpha$ (`2k - 1`
    slots per position, so that no product of coordinates overlaps the
    next position), one product of integers, the sums read back slot by
    slot, each shifted by half the range of a slot so that no carry
    crosses one (a sum is bounded by the number of products times the
    largest coordinates).

    >>> from sympy_extras.polys.domains.algebraicfield import kronecker_product
    >>> kronecker_product([[1, 2], [3]], [[-1, 1], [0, 5]], 2, 3)  # (alpha + 2 + 3 t)(-alpha + 1 + 5 t)
    [[-1, -1, 2], [0, 2, 13], [0, 0, 15]]
    """
    width = 2 * k - 1
    largest_f = max((abs(v) for c in f for v in c), default=0)
    largest_g = max((abs(v) for c in g for v in c), default=0)
    bound = largest_f * largest_g * min(len(f), len(g)) * k
    size = (bound.bit_length() + 2 + 7) // 8
    slots = (len(f) + len(g) - 1) * width
    product = _packed(f, width, size) * _packed(g, width, size)
    half = 1 << (8 * size - 1)
    offset = int.from_bytes(half.to_bytes(size, 'little') * slots, 'little')
    data = (product + offset).to_bytes(size * slots, 'little')
    result: list[list[int]] = []
    for J in range(min(count, len(f) + len(g) - 1)):
        base = J * width * size
        result.append([int.from_bytes(data[base + i * size:base + (i + 1) * size], 'little') - half
                       for i in range(width - 1, -1, -1)])
    return result


def _cleared_polynomial(f: list[list[Fraction]]) -> tuple[list[list[int]], int]:
    """The coefficients of a polynomial over the field as integer
    coordinates over one common denominator."""
    denominator = lcm(*[c.denominator for a in f for c in a])
    return [[c.numerator*(denominator//c.denominator) for c in a] for a in f], denominator


def _inverse_modulo(a: list[int], m: list[int]) -> tuple[list[int], int]:
    """``s`` and the integer ``c`` with ``s a = c`` modulo ``m``, for
    ``0 <= deg a < deg m``: the subresultant remainder sequence of ``m``
    and ``a`` with the cofactors of ``a``, whose divisions are exact too.
    ``ValueError`` when ``a`` and ``m`` are not coprime."""
    f, g = m, a
    u: list[int] = []
    v: list[int] = [1]
    leading, height = 1, 1
    while len(g) > 1:
        drop = len(f) - len(g)
        quotient, rest, _ = _divided(f, g)
        scale = g[0]**(drop + 1)
        product = ZZ.dense_mul(quotient, v)
        # scale*u - quotient*v
        size = max(len(u), len(product))
        w = [0]*(size - len(u)) + [scale*c for c in u]
        for i, c in enumerate(product, size - len(product)):
            w[i] -= c
        divisor = leading*height**drop
        if not rest:
            raise ValueError('%s and %s are not coprime' % (a, m))
        f, g = g, [c//divisor for c in rest]
        u, v = v, _stripped([c//divisor for c in w])
        leading = f[0]
        height = leading if drop == 1 else leading**drop//height**(drop - 1) if drop > 1 else height
    return v, g[0]


class AlgebraicField(Domain[list[Fraction]]):
    """The field ``QQ(alpha)`` with ``alpha`` a root of the monic
    irreducible ``minpoly`` (coefficients highest degree first) and
    ``alpha_expr`` the expression of the root in the typed core, used by
    the conversions."""

    is_field = True
    is_ordered = False
    characteristic = 0
    divides_by_inverse = True

    def __init__(self, minpoly: list[Fraction], alpha_expr: Expr) -> None:
        if densebasic.dup_degree(minpoly) < 1 or minpoly[0] != 1:
            raise ValueError('the minimal polynomial must be monic of positive degree')
        self.minpoly: list[Fraction] = list(minpoly)
        self.degree: int = densebasic.dup_degree(minpoly)
        #: the minimal polynomial with integer coefficients
        self._integral: list[int] = _cleared(self.minpoly)[0]
        self.alpha_expr: Expr = alpha_expr
        self.name: str = 'QQ<%s>' % (alpha_expr,)

    @property
    def zero(self) -> list[Fraction]:
        return []

    @property
    def one(self) -> list[Fraction]:
        return [Fraction(1)]

    @property
    def alpha(self) -> list[Fraction]:
        """The generator itself."""
        return [Fraction(1), Fraction(0)] if self.degree > 1 else self._reduce([Fraction(1), Fraction(0)])

    def _reduce(self, a: list[Fraction]) -> list[Fraction]:
        """A list of coefficients as an element: leading zeros removed,
        reduced modulo the minimal polynomial."""
        a = densebasic.dup_strip(a, QQ)
        if densebasic.dup_degree(a) < self.degree:
            return a
        return densearith.dup_rem(a, self.minpoly, QQ)

    def is_zero(self, a: list[Fraction]) -> bool:
        return not a

    def is_one(self, a: list[Fraction]) -> bool:
        return a == [Fraction(1)]

    def is_unit(self, a: list[Fraction]) -> bool:
        return bool(a)

    def add(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return densearith.dup_add(a, b, QQ)

    def sub(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return densearith.dup_sub(a, b, QQ)

    def neg(self, a: list[Fraction]) -> list[Fraction]:
        return densearith.dup_neg(a, QQ)

    def mul(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        if not a or not b:
            return []
        if len(a) == 1 or len(b) == 1:
            c, element = (a[0], b) if len(a) == 1 else (b[0], a)
            if c and element[0] and len(element) <= self.degree:
                # a nonzero rational times a reduced element: reduced
                return [c*v for v in element] if c != 1 else list(element)
            return self._reduce(densearith.dup_mul(a, b, QQ))
        f, denominator = _cleared(a)
        g, other = (f, denominator) if a is b else _cleared(b)
        _, rest, steps = _divided(ZZ.dense_mul(f, g), self._integral)
        denominator *= other*self._integral[0]**steps
        return [Fraction(c, denominator) for c in rest]

    def cleared(self, a: list[Fraction]) -> tuple[list[int], int]:
        """The coordinates of ``a`` as integers over a positive common
        denominator (``([], 1)`` for zero), for sums of products
        accumulated over the integers (:meth:`from_cleared`)."""
        if not a:
            return [], 1
        return _cleared(a)

    def from_cleared(self, f: list[int], denominator: int) -> list[Fraction]:
        """The element `f(\\alpha)/\\text{denominator}` for integer
        coefficients ``f`` (highest degree first) of any degree: reduced
        modulo the minimal polynomial once, so that a sum of products
        of elements over common denominators costs one reduction.

        >>> from fractions import Fraction
        >>> from sympy_extras.core import sqrt, Integer
        >>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
        >>> K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
        >>> K.from_cleared([1, 0, 3], 2)  # (alpha**2 + 3)/2
        [Fraction(5, 2)]
        """
        f = _stripped(f)
        if len(f) > self.degree:
            _, f, steps = _divided(f, self._integral)
            denominator *= self._integral[0]**steps
        return [Fraction(c, denominator) for c in f]

    has_dense_kernels = True

    def dense_mul(self, f: list[list[Fraction]], g: list[list[Fraction]]) -> list[list[Fraction]]:
        """The product of dense polynomials over the field: a scalar
        multiple coefficient by coefficient, otherwise both polynomials over
        common denominators multiplied over the integers at once
        (:func:`kronecker_product`) and each coefficient of the product
        reduced once (the same canonical coefficients as the schoolbook
        product).

        >>> from fractions import Fraction
        >>> from sympy_extras.core import sqrt, Integer
        >>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
        >>> K = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], sqrt(Integer(2)))
        >>> f = [K.one, K.alpha]  # x + sqrt(2)
        >>> K.dense_mul(f, [K.one, K.neg(K.alpha)])  # x**2 - 2
        [[Fraction(1, 1)], [], [Fraction(-2, 1)]]
        """
        if not f or not g:
            return []
        if len(f) == 1 or len(g) == 1:
            c, h = (f[0], g) if len(f) == 1 else (g[0], f)
            return [self.mul(c, a) if a else a for a in h]
        F, a = _cleared_polynomial(f)
        G, b = _cleared_polynomial(g)
        denominator = a*b
        count = len(f) + len(g) - 1
        return [self.from_cleared(c, denominator) for c in kronecker_product(F, G, self.degree, count)]

    def dense_div(self, f: list[list[Fraction]], g: list[list[Fraction]]
                  ) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
        """The quotient and the remainder of dense polynomials over the
        field (the division of :func:`~sympy_extras.polys.densearith.dup_div`,
        one inversion of the leading coefficient)."""
        if not g:
            raise ZeroDivisionError('polynomial division by zero')
        df, dg = len(f) - 1, len(g) - 1
        if df < dg:
            return [], list(f)
        inverse = self.invert(g[0])
        quotient: list[list[Fraction]] = [[] for _ in range(df - dg + 1)]
        remainder = list(f)
        for i in range(df - dg + 1):
            c = remainder[i]
            if not c:
                continue
            q = self.mul(c, inverse)
            quotient[i] = q
            for j in range(1, dg + 1):
                if g[j]:
                    remainder[i + j] = self.sub(remainder[i + j], self.mul(q, g[j]))
            remainder[i] = []
        return densebasic.dup_strip(quotient, self), densebasic.dup_strip(remainder[df - dg + 1:], self)

    def exquo(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return self.mul(a, self.invert(b))

    def quo(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return self.exquo(a, b)

    def rem(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        if not b:
            raise ZeroDivisionError('division by zero in %s' % self.name)
        return []

    def invert(self, a: list[Fraction]) -> list[Fraction]:
        if not a:
            raise ZeroDivisionError('0 has no inverse')
        if len(a) == 1:
            return [1/a[0]]
        f, denominator = _cleared(densearith.dup_rem(a, self.minpoly, QQ) if len(a) > self.degree else a)
        content = gcd(*f)
        if content == 0:
            raise ZeroDivisionError('0 has no inverse')
        s, c = _inverse_modulo([v//content for v in f], self._integral)
        c *= content
        return [Fraction(v*denominator, c) for v in s]

    def gcd(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return [] if not a and not b else self.one

    def lcm(self, a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
        return [] if not a or not b else self.one

    has_dense_gcd = True

    def gcd_dense(self, f: list[list[Fraction]], g: list[list[Fraction]]) -> list[list[Fraction]]:
        """The monic gcd of two polynomials over the field: modular
        (:func:`~sympy_extras.polys.numberfields.modgcd.dup_algebraic_gcd`),
        the same polynomial as the Euclidean algorithm gives."""
        if f and g and (len(f) == 1 or len(g) == 1):
            return [self.one]
        if self.degree == 1 and f and g:
            # the rationals: over QQ itself, by the subresultants over ZZ
            # beyond the smallest degrees
            f_q = [c[0] if c else Fraction(0) for c in f]
            g_q = [c[0] if c else Fraction(0) for c in g]
            if min(len(f), len(g)) > 3:
                h = euclidtools.dup_qq_gcd(f_q, g_q)
            else:
                h = euclidtools.dup_euclid(f_q, g_q, QQ)
            return [[c] if c else [] for c in h]
        from ..numberfields.modgcd import dup_algebraic_gcd
        return dup_algebraic_gcd(f, g, self)

    def gcdex(self, a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction], list[Fraction]]:
        if a:
            return self.invert(a), [], self.one
        if b:
            return [], self.invert(b), self.one
        return [], [], []

    def canonical_unit(self, a: list[Fraction]) -> list[Fraction]:
        return self.one if not a else self.invert(a)

    def norm(self, a: list[Fraction]) -> Fraction:
        """The norm ``N(a)``, the product of the conjugates: the resultant
        of the minimal polynomial and ``a`` as a polynomial in
        ``alpha``."""
        if not a:
            return Fraction(0)
        return euclidtools.dup_resultant(self.minpoly, a, QQ)

    def characteristic_polynomial(self, a: list[Fraction]) -> list[Fraction]:
        """The characteristic polynomial of ``a`` (in a new variable
        ``t``): the resultant in ``alpha`` of the minimal polynomial and
        ``t - a(alpha)``, a polynomial in ``t`` of degree ``[K : QQ]``."""
        from .polynomialring import PolynomialRing
        R = PolynomialRing(QQ, 't')
        # t - a(alpha) as a polynomial in alpha with coefficients in QQ[t]
        constant: list[Fraction] = [Fraction(1), Fraction(0)]  # t
        coefficients: list[list[Fraction]] = [[-c] if c else [] for c in a]
        if coefficients:
            coefficients[-1] = densearith.dup_add(coefficients[-1], constant, QQ)
        else:
            coefficients = [constant]
        m_t: list[list[Fraction]] = [[c] if c else [] for c in self.minpoly]
        result = euclidtools.dup_resultant(m_t, densebasic.dup_strip(coefficients, R), R)
        return densetools.dup_monic(result, QQ)

    def minimal_polynomial(self, a: list[Fraction]) -> list[Fraction]:
        """The minimal polynomial of ``a`` over ``QQ``: the square-free part
        of its characteristic polynomial."""
        return sqfreetools.dup_sqf_part(self.characteristic_polynomial(a), QQ)

    def factor_dense(self, f: list[list[Fraction]]) -> tuple[list[Fraction], list[tuple[list[list[Fraction]], int]]]:
        from ..factortools import dup_ext_factor
        return dup_ext_factor(f, self)

    def from_int(self, n: int) -> list[Fraction]:
        return [Fraction(n)] if n else []

    def from_rational(self, q: Fraction) -> list[Fraction]:
        return [q] if q else []

    def convert(self, a: U, K: Domain[U]) -> list[Fraction]:
        """The element ``a`` of the domain ``K`` in this field; an element of
        another number field through the image of its generator, which
        must be a root of that field's minimal polynomial
        (:meth:`from_field`)."""
        if isinstance(K, AlgebraicField) and isinstance(a, list):
            element = [c for c in a if isinstance(c, Fraction)]
            if K.minpoly == self.minpoly and K.alpha_expr == self.alpha_expr:
                return element
            return self.from_field(element, K)
        if isinstance(K, RationalField) and isinstance(a, Fraction):
            return self.from_rational(a)
        if isinstance(K, IntegerRing) and isinstance(a, int):
            return self.from_int(a)
        return self.from_expr(K.to_expr(a))

    def from_field(self, a: list[Fraction], K: AlgebraicField) -> list[Fraction]:
        """The element ``a`` of the number field ``K`` in this field: its
        polynomial in the generator of ``K`` evaluated at the image of that
        generator, read from ``K.alpha_expr`` by :meth:`from_expr`.

        The image must be a root of the minimal polynomial of ``K``,
        otherwise the map is no homomorphism and ``ValueError`` is raised
        (a rational number converts whatever the generator). So two
        fields whose generators are the same symbol with different
        minimal polynomials are not identified (SymPy's
        ``FiniteExtension.unify`` identified them, so that the generator
        of ``QQ[x]/(x**2 - 3)`` squared to 2 in the unified domain,
        sympy/sympy#32185 GA3).

        Examples
        ========

        >>> from fractions import Fraction
        >>> from sympy_extras.core import Symbol
        >>> from sympy_extras.polys.domains.algebraicfield import AlgebraicField
        >>> t = Symbol('t')
        >>> K2 = AlgebraicField([Fraction(1), Fraction(0), Fraction(-2)], t)
        >>> K3 = AlgebraicField([Fraction(1), Fraction(0), Fraction(-3)], t)
        >>> K2.from_field(K3.alpha, K3)
        Traceback (most recent call last):
        ...
        ValueError: t is not a root of t**2 - 3 in QQ<t>
        >>> L = AlgebraicField([Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(-2)], t)
        >>> L.to_expr(L.from_field([Fraction(1), Fraction(1)], AlgebraicField(K2.minpoly, t**2)))
        t**2 + 1
        """
        if len(a) <= 1:
            # a rational number
            return list(a)
        image = self.from_expr(K.alpha_expr)
        value = self.zero
        for c in K.minpoly:
            value = self.add(self.mul(value, image), self.from_rational(c))
        if value:
            variable = K.alpha_expr if isinstance(K.alpha_expr, Symbol) else Symbol('x')
            raise ValueError('%s is not a root of %s in %s'
                             % (K.alpha_expr, K._polynomial_expr(K.minpoly, variable), self.name))
        result = self.zero
        for c in a:
            result = self.add(self.mul(result, image), self.from_rational(c))
        return result

    def _polynomial_expr(self, f: list[Fraction], variable: Expr) -> Expr:
        n = len(f) - 1
        return add(*[mul(QQ.to_expr(c), pow(variable, Integer(n - i))) for i, c in enumerate(f) if c])

    def to_expr(self, a: list[Fraction]) -> Expr:
        """The element as a core expression in ``alpha_expr``."""
        n = len(a) - 1
        parts: list[Expr] = []
        for i, c in enumerate(a):
            if c:
                k = n - i
                power = self.alpha_expr if k == 1 else pow(self.alpha_expr, Integer(k))
                parts.append(QQ.to_expr(c) if k == 0 else mul(QQ.to_expr(c), power))
        return add(*parts) if parts else Integer(0)

    def from_expr(self, e: Expr) -> list[Fraction]:
        """A core expression built from rational numbers and ``alpha_expr``
        (and, when ``alpha_expr`` is a radical ``b**(1/n)``, the powers
        ``b**(k/n)``) by sums, products and integer powers."""
        alpha = self.alpha_expr
        radical_base: Expr = Integer(0)
        radical_index = 0
        if isinstance(alpha, Pow) and isinstance(alpha.exp, Rational) and alpha.exp.p == 1 and alpha.exp.q > 1:
            radical_base, radical_index = alpha.base, alpha.exp.q
        if e == alpha:
            return self.alpha
        if isinstance(e, Rational):
            return self.from_rational(QQ.from_expr(e))
        if radical_index and isinstance(e, Pow) and e.base == radical_base and isinstance(e.exp, Rational) \
                and e.exp.q == radical_index:
            k = e.exp.p
            return self.pow(self.alpha, k) if k >= 0 else self.pow(self.invert(self.alpha), -k)
        if isinstance(e, Add):
            total = self.zero
            for a in e.args:
                total = self.add(total, self.from_expr(a))
            return total
        if isinstance(e, Mul):
            product = self.one
            for a in e.args:
                product = self.mul(product, self.from_expr(a))
            return product
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            base = self.from_expr(e.base)
            n = e.exp.p
            return self.pow(base, n) if n >= 0 else self.pow(self.invert(base), -n)
        raise ValueError('%s is not an element of %s' % (e, self.name))

    def to_str(self, a: list[Fraction]) -> str:
        return str(self.to_expr(a))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AlgebraicField) and other.minpoly == self.minpoly and other.alpha_expr == self.alpha_expr

    def __hash__(self) -> int:
        return hash(('AlgebraicField', tuple(self.minpoly), self.alpha_expr))
