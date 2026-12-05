r"""Arithmetic on the zeros of an irreducible polynomial, for the
singular value decomposition by cases.

Where the formulas of the generic decomposition of a matrix with symbols
fail on a curve $g(a, b) = 0$ which is not the graph of a polynomial
(``a**2 + b**2 = 1``), or at an irrational number in a matrix with
another symbol (``a**2 = 2``), the matrix is decomposed again *on* these
zeros: with the entries taken modulo $g$. As $g$ is irreducible over the
rational numbers, the polynomials modulo $g$ are an integral domain, and
its field of fractions is

.. math:: L = K[x] / (g), \qquad K = \mathbb{Q}(\text{the other symbols}),

for any symbol $x$ of $g$ (*the main symbol*). :class:`LocusField` does
the arithmetic of $L$ on expressions: an element is a quotient $P/Q$ in
lowest terms of expanded polynomials, $P$ of a degree in $x$ below that
of $g$ and $Q$ without $x$, which is unique: an expression vanishes at
the generic point of the zeros of $g$ when its form is 0. An inverse is
the solution of a linear system over $K$ (the multiplication by an
element of $L$ is a linear map of the vector space $L$ over $K$).

An identity between two such forms $P_1/Q_1 = P_2/Q_2$ in $L$ is the
statement that $g$ divides $P_1 Q_2 - P_2 Q_1$, so that it holds at
*every* zero of $g$ where neither denominator vanishes: the zeros of the
denominators which are used are among the special points of a
decomposition on the zeros of $g$.

The imaginary unit of a matrix with complex entries is a symbol $j$ here
with the relation $j^2 = -1$ (:attr:`LocusField.unit`), so that all the
polynomials have rational coefficients; without a polynomial $g$ the
field is that of the rational functions of the symbols, with $j$.

The polynomials in one unknown over $L$ are lists of coefficients, the
highest degree first. :meth:`LocusField.classes` is Yun's algorithm [1]_:
the characteristic polynomial of the Gram matrix modulo $g$ is the
product of the powers $h_i^i$ of monic polynomials without multiple
roots, which are coprime, so that the roots of $h_i$ are the eigenvalues
of multiplicity $i$ at the generic point of the zeros of $g$.

Examples
========

>>> from sympy_extras.core import Symbol
>>> from sympy_extras.matrices.svd_locus import LocusField
>>> a, b, t = Symbol('a'), Symbol('b'), Symbol('t')
>>> L = LocusField(a**2 + b**2 - 1, None)
>>> L.main, L.normal(a**3 + b**2), L.normal(1/a), L.normal((1 - b**2)/a)
(a, -a*b**2 + a + b**2, -a/(b**2 - 1), a)
>>> L.classes(L.coefficients((t - a**2)*(t + b**2 - 1)*(t - 2), t))
[([1, -2], 1), ([1, b**2 - 1], 2)]

References
==========

.. [1] D. Y. Y. Yun, *On square-free decomposition algorithms*, SYMSAC
       '76, 26-35.
.. [2] K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
       Algebra*, Kluwer, 1992, Section 8.2 (the square-free
       factorisation) and Chapter 2 (quotient fields and extensions).
"""
from __future__ import annotations

from typing import Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.polytools import Poly

from .dense import ExprMatrix
from .linalg import det, linear_solve, normal

__all__ = ['LocusField']


def _symbols_of(e: Expr) -> list[Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)


def _parts(e: Expr) -> tuple[Expr, Expr]:
    """The numerator and the denominator of a quotient of polynomials."""
    numerator, denominator = e.together().as_numer_denom()
    return numerator, denominator


class LocusField:
    """The field of the rational functions on the zeros of ``relation``,
    a polynomial in symbols with rational coefficients which is
    irreducible over the rational numbers (``None``: the rational
    functions of the symbols), with the imaginary unit written as the
    symbol ``unit`` when it is given.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.matrices.svd_locus import LocusField
    >>> a, b, j = Symbol('a'), Symbol('b'), Symbol('j')
    >>> LocusField(a**2 - 2, j).normal((a + j)**3/(a + b))
    (-a*b - 5*a*j + 5*b*j + 2)/(b**2 - 2)
    >>> LocusField(a*b - 1, None).normal(a**2 + b)
    (b**3 + 1)/b**2
    """

    def __init__(self, relation: Optional[Expr], unit: Optional[Symbol]) -> None:
        self.relation: Optional[Expr] = None if relation is None else expand(relation)
        self.unit: Optional[Symbol] = unit
        #: the main symbol and the coefficients of the relation in it, the highest degree first
        self.main: Optional[Symbol] = None
        self.modulus: list[Expr] = []
        #: whether the leading coefficient is a number: the remainders are polynomials
        self.monic: bool = True
        if self.relation is not None:
            best: Optional[tuple[int, int, str]] = None
            for x in _symbols_of(self.relation):
                coefficients = Poly(self.relation, x).all_coeffs()
                key = (0 if isinstance(coefficients[0], Rational) else 1, len(coefficients), x.name)
                if best is None or key < best:
                    best = key
                    self.main = x
                    self.modulus = coefficients
            if self.main is None:
                raise ValueError('a relation without symbols: %s' % (relation,))
            self.monic = isinstance(self.modulus[0], Rational)

    @property
    def degree(self) -> int:
        """The degree of the field over the rational functions of the
        other symbols."""
        return len(self.modulus) - 1 if self.modulus else 1

    def conjugate(self, e: Expr) -> Expr:
        """The complex conjugate, the symbols being real."""
        if self.unit is None or not e.has(self.unit):
            return e
        rule: dict[Basic, Basic] = {self.unit: -self.unit}
        conjugated = e.xreplace(rule)
        if not isinstance(conjugated, Expr):
            raise TypeError('not an expression: %s' % (conjugated,))
        return conjugated

    def _without_unit_powers(self, polynomial: Expr) -> Expr:
        """The polynomial with ``unit**2`` replaced by -1."""
        unit = self.unit
        polynomial = expand(polynomial)
        if unit is None or not polynomial.has(unit):
            return polynomial
        coefficients = Poly(polynomial, unit).all_coeffs()[::-1]
        signs = (1, 1, -1, -1)
        real = add(*[signs[k % 4]*c for k, c in enumerate(coefficients) if k % 2 == 0])
        imaginary = add(*[signs[k % 4]*c for k, c in enumerate(coefficients) if k % 2 == 1])
        return expand(real + imaginary*unit)

    def _remainder(self, polynomial: Expr) -> Expr:
        """The remainder of a polynomial in the main symbol (with
        coefficients which are rational functions of the others) by the
        relation."""
        x = self.main
        if x is None or not polynomial.has(x):
            return polynomial
        coefficients = Poly(polynomial, x).all_coeffs()
        size = len(self.modulus)
        leading = self.modulus[0]
        while len(coefficients) >= size:
            factor = coefficients[0]/leading
            for k in range(1, size):
                difference = coefficients[k] - factor*self.modulus[k]
                coefficients[k] = expand(difference) if self.monic else normal(difference)
            coefficients.pop(0)
        top = len(coefficients) - 1
        return add(*[c*x**(top - k) for k, c in enumerate(coefficients)])

    def _reduced(self, e: Expr) -> tuple[Expr, Expr]:
        """A numerator of a degree below that of the relation and a
        denominator without the main symbol nor the unit, of a quotient
        of polynomials."""
        numerator, denominator = _parts(normal(e))
        unit = self.unit
        if unit is not None:
            if denominator.has(unit):
                other = self.conjugate(denominator)
                numerator, denominator = numerator*other, denominator*other
            numerator = self._without_unit_powers(numerator)
            denominator = self._without_unit_powers(denominator)
        x = self.main
        if x is not None:
            if denominator.has(x):
                denominator = self._remainder(expand(denominator))
            if denominator.has(x):
                # a polynomial in the main symbol whose coefficients are rational functions of the others
                numerator = numerator*self._inverse(denominator)
                denominator = Integer(1)
            numerator, lower = _parts(normal(numerator))
            denominator = denominator*lower
            numerator = self._remainder(expand(numerator))
            if not self.monic:
                numerator, lower = _parts(normal(numerator))
                denominator = denominator*lower
        return self._without_unit_powers(numerator), denominator

    def _inverse(self, element: Expr) -> Expr:
        """The inverse of a polynomial of a degree below that of the
        relation in the main symbol, which is not zero: the solution
        ``w`` of ``element*w = 1`` as a linear system on the coordinates
        in the powers of the main symbol."""
        x = self.main
        if x is None:
            raise ValueError('no relation')
        size = self.degree
        zero: Expr = Integer(0)
        one: Expr = Integer(1)
        columns: list[list[Expr]] = []
        for k in range(size):
            product = self._remainder(expand(element*x**k) if self.monic else normal(element*x**k))
            coefficients = Poly(product, x).all_coeffs()[::-1] if product.has(x) else [product]
            columns.append(coefficients + [zero]*(size - len(coefficients)))
        matrix = ExprMatrix(size, size, [columns[k][i] for i in range(size) for k in range(size)])
        solution = linear_solve(matrix, ExprMatrix(size, 1, [one] + [zero]*(size - 1)))
        if solution is None or solution.nullspace:
            raise ZeroDivisionError('%s vanishes on the zeros of %s' % (element, self.relation))
        return add(*[solution.particular[k, 0]*x**k for k in range(size)])

    def normal(self, e: Expr) -> Expr:
        """The form of a rational expression in the field: a quotient in
        lowest terms of expanded polynomials, the numerator of a degree
        below that of the relation in the main symbol and the
        denominator without it (and without the unit)."""
        numerator, denominator = self._reduced(e)
        if numerator == 0:
            return numerator
        return normal(numerator/denominator)

    def is_zero(self, e: Expr) -> bool:
        """Whether the expression vanishes identically on the zeros of
        the relation."""
        return self._reduced(e)[0] == 0

    def fraction(self, e: Expr) -> tuple[Expr, Expr]:
        """The numerator and the denominator of the form of ``e``."""
        return _parts(self.normal(e))

    # polynomials in one unknown over the field: the coefficients, the highest degree first

    def coefficients(self, e: Expr, unknown: Symbol) -> list[Expr]:
        """The coefficients in the field of an expression which is a
        polynomial in ``unknown`` (``[]`` for 0)."""
        numerator, denominator = _parts(self.normal(e))
        if numerator == 0:
            return []
        if not numerator.has(unknown):
            return [normal(numerator/denominator)]
        return [normal(c/denominator) for c in Poly(numerator, unknown).all_coeffs()]

    def value(self, polynomial: Sequence[Expr], unknown: Expr) -> Expr:
        """The polynomial as an expression in ``unknown``."""
        top = len(polynomial) - 1
        return add(*[c*unknown**(top - k) for k, c in enumerate(polynomial)])

    def _stripped(self, polynomial: Sequence[Expr]) -> list[Expr]:
        result = [self.normal(c) for c in polynomial]
        while result and result[0] == 0:
            result.pop(0)
        return result

    def monic_polynomial(self, polynomial: Sequence[Expr]) -> list[Expr]:
        if not polynomial:
            return []
        one: Expr = Integer(1)
        if polynomial[0] == 1:
            return list(polynomial)
        return [one] + [self.normal(c/polynomial[0]) for c in polynomial[1:]]

    def divide(self, f: Sequence[Expr], g: Sequence[Expr]) -> tuple[list[Expr], list[Expr]]:
        """The quotient and the remainder of ``f`` by the monic ``g``."""
        if not g or g[0] != 1:
            raise ValueError('a divisor which is not monic')
        remainder = list(f)
        quotient: list[Expr] = []
        while len(remainder) >= len(g):
            factor = remainder[0]
            quotient.append(factor)
            if factor != 0:
                for k in range(1, len(g)):
                    remainder[k] = self.normal(remainder[k] - factor*g[k])
            remainder.pop(0)
        while remainder and remainder[0] == 0:
            remainder.pop(0)
        return quotient, remainder

    def gcd(self, f: Sequence[Expr], g: Sequence[Expr]) -> list[Expr]:
        """The monic greatest common divisor (Euclid's algorithm)."""
        first, second = list(f), list(g)
        while second:
            second = self.monic_polynomial(second)
            first, second = second, self.divide(first, second)[1]
        return self.monic_polynomial(first)

    def derivative(self, f: Sequence[Expr]) -> list[Expr]:
        top = len(f) - 1
        return [self.normal((top - k)*c) for k, c in enumerate(f[:-1])]

    def subtract(self, f: Sequence[Expr], g: Sequence[Expr]) -> list[Expr]:
        zero: Expr = Integer(0)
        size = max(len(f), len(g))
        first = [zero]*(size - len(f)) + list(f)
        second = [zero]*(size - len(g)) + list(g)
        return self._stripped([x - y for x, y in zip(first, second)])

    def multiply(self, f: Sequence[Expr], g: Sequence[Expr]) -> list[Expr]:
        if not f or not g:
            return []
        zero: Expr = Integer(0)
        result = [zero]*(len(f) + len(g) - 1)
        for i, x in enumerate(f):
            for k, y in enumerate(g):
                result[i + k] = result[i + k] + x*y
        return [self.normal(c) for c in result]

    def classes(self, polynomial: Sequence[Expr]) -> list[tuple[list[Expr], int]]:
        """``(h, i)`` with ``polynomial`` (monic) the product of the
        ``h**i``, the ``h`` monic without multiple roots and coprime:
        Yun's algorithm."""
        f = list(polynomial)
        if len(f) < 2:
            return []
        derived = self.derivative(f)
        common = self.gcd(f, derived)
        b = self.divide(f, common)[0]
        c = self.divide(derived, common)[0]
        found: list[tuple[list[Expr], int]] = []
        index = 1
        while len(b) > 1:
            d = self.subtract(c, self.derivative(b))
            h = self.gcd(b, d)
            if len(h) > 1:
                found.append((h, index))
            b = self.divide(b, h)[0]
            c = self.divide(d, h)[0]
            index += 1
        return found

    def norm(self, element: Sequence[Expr], modulus: Sequence[Expr]) -> Expr:
        """The product of the values of the polynomial ``element`` at
        the roots of the monic ``modulus`` (their resultant): the
        determinant of the multiplication by the element modulo
        ``modulus``."""
        size = len(modulus) - 1
        zero: Expr = Integer(0)
        if size == 0:
            return Integer(1)
        current = self.divide(element, modulus)[1]
        columns: list[list[Expr]] = []
        for _ in range(size):
            columns.append([zero]*(size - len(current)) + current)
            current = self.divide(current + [zero], modulus)[1]
        return self.normal(det(ExprMatrix(size, size, [columns[k][i] for i in range(size) for k in range(size)])))
