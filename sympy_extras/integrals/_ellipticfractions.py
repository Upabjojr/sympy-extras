r"""Partial fractions over a typed field of constants, for the reduction
of elliptic integrals (:mod:`sympy_extras.integrals.elliptic`).

The reduction to Legendre's integrals needs the partial fractions of a
rational function `Q(s)` whose coefficients are constants of the
integral: rational numbers, algebraic numbers (the real root of the
cubic, the radical `A = \sqrt{(a - p)^2 + q^2}` of the cosine map),
parameters. Done on expressions, with a symbol standing for every
irrational constant and ``cancel`` after every step, the constants are
taken for independent variables: the intermediate fractions grow with
the number of constants, and the relations between them (`c^3 = 2`,
`A^2 = 3 r^2 + 1`) are applied at the end, if at all. Here the constants
are elements of a typed field `K` of the polynomial layer
(:mod:`sympy_extras.polys.domains`), in which every element has one
reduced form:

* `\mathbb{Q}` (:class:`RationalConstants`);
* the number field `\mathbb{Q}(\theta)` of the radicals of rational
  numbers and `i` among the constants, through a primitive element
  (:class:`AlgebraicConstants`,
  :class:`~sympy_extras.polys.domains.algebraicfield.AlgebraicField`);
* `K_0(r)`, the rational functions of one parameter over one of these
  (:class:`FunctionConstants`, the dense
  :class:`~sympy_extras.polys.domains.fractionfield.FractionField`);
* `\mathbb{Q}(y_1, \dots, y_k)`, the rational functions of several
  symbols, the constants which are not algebraic numbers (`\pi`, the
  root of a parameter) among them as independent symbols
  (:class:`SymbolConstants`,
  :class:`~sympy_extras.polys.domains.sparsefractionfield.SparseFractionField`);
* `K_0[A]/(A^2 - N)` for a symbol `A` standing for the positive square
  root of an element `N` of one of the fields above
  (:class:`RadicalConstants`,
  :class:`~sympy_extras.polys.domains.quotientfield.QuotientField`).
  When `N` is a square in `K_0` this ring has zero divisors: the
  identities computed in it hold for both square roots, and a division
  by a zero divisor raises (no value is given then).

The rational functions of the variable are quotients of dense
polynomials over `K`; :func:`decompose` computes the partial fractions
from the roots of the denominator in `K`: the Taylor coefficients at a
root `p` of multiplicity `k` of `Q (s - p)^k`, by the division of two
power series, are the numerators of `1/(s - p)^{k - n}` [1]_. The roots
are looked for among *candidates* which the caller knows (the images of
the poles of the integrand under the substitution), by exact division,
then by the factorisation of the field (over `\mathbb{Q}` and number
fields the typed ones, otherwise that of the expression with the
constants as symbols, each root checked by division in `K`). The
quotients are made coprime by dividing out the linear factors at these
roots: the Euclidean algorithm over a field of rational functions,
whose coefficients grow at every step, is only used when a factor of a
denominator is left.

:class:`Fractions` is the interface on expressions which the reduction
uses; :func:`constant_field` chooses the field from the expressions.

Examples
========

>>> from sympy_extras.core import Symbol, sqrt
>>> from sympy_extras.integrals._ellipticfractions import constant_field
>>> s = Symbol('s')
>>> field = constant_field([sqrt(2)], [s])
>>> field.normal(1/(1 + sqrt(2)))
-1 + sqrt(2)
>>> parts = field.partial_fractions(1/((s - sqrt(2))**2*(s + 1)))
>>> parts.polynomial, [(alpha, beta, sorted(powers.items())) for alpha, beta, powers in parts.poles]
({}, [(1, 1, [(1, 3 - 2*sqrt(2))]), (1, -sqrt(2), [(1, -3 + 2*sqrt(2)), (2, -1 + sqrt(2))])])

References
==========

.. [1] K. O. Geddes, S. R. Czapor, G. Labahn, *Algorithms for Computer
       Algebra*, Kluwer, 1992, Section 2.8 (quotient fields), 8.8
       (algebraic extensions) and 11.5 (partial fractions).
.. [2] M. Bronstein, *Symbolic Integration I*, 2nd ed., Springer, 2005,
       Section 2.7 (the full partial fraction decomposition).
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from typing import Final, Generic, Optional, Sequence, TypeVar

from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.cad.indexedroot import indexed_root
from sympy_extras.polys.densearith import dup_add, dup_div, dup_mul, dup_mul_ground, dup_pow, dup_sub
from sympy_extras.polys.densebasic import dup_degree, dup_strip
from sympy_extras.polys.densetools import dup_diff, dup_eval, dup_mirror, dup_shift
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.euclidtools import dup_gcd
from sympy_extras.polys.factortools import dup_ext_factor, dup_qq_factor
from sympy_extras.polys.rings import PolyElement
from sympy_extras.polys.rootisolation import dup_count_real_roots, dup_isolate_real_roots_sqf, dup_refine_real_root
from sympy_extras.polys.numberfields.qqbar import Algebraic, primitive_element
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import factor_list

__all__ = ['Fractions', 'PartialFractions', 'Constants', 'RationalConstants', 'AlgebraicConstants',
           'SymbolConstants', 'FunctionConstants', 'RadicalConstants', 'constant_field', 'constant_signature', 'decompose',
           'sign_on_interval', 'VARIES', 'Bound', 'real_roots_between', 'rational_between', 'region_sign']

T = TypeVar('T')

_COUNTER = itertools.count()

#: what the arithmetic of a field raises on an expression which is not
#: one of its elements, a division by zero or by a zero divisor
_FAILURES = (ValueError, ZeroDivisionError, BasePolynomialError, NotImplementedError, TypeError)


def _fresh(name: str, **assumptions: bool) -> Dummy:
    """A dummy with a name of its own: the typed polynomials map their
    symbols by name, so two dummies ``A`` (the radicals ``A`` and ``B`` of
    the cosine map) or a dummy ``y`` beside a parameter ``y`` would be
    taken for one symbol."""
    return Dummy('%s%d' % (name, next(_COUNTER)), **assumptions)


def _expr(b: Basic) -> Expr:
    if not isinstance(b, Expr):
        raise TypeError("expected an expression, got %s" % (b,))
    return b


# ---------------------------------------------------------------------------
# Polynomials with irrational constants in their coefficients

class _Placeholders:
    """The irrational constants of expressions (``sqrt(3)``, ``pi``, an
    indexed root) replaced by dummies, so that the typed polynomials,
    which have no domain ``EX``, take them as parameters (SymPy's
    ``cancel`` takes them as generators too); :meth:`restore` puts them
    back, the rebuilt nodes evaluated. With a ``variable``, every
    subexpression free of it which is not a polynomial in symbols
    (``sqrt(a)``) is a placeholder too, a parameter of the polynomials in
    the variable."""

    def __init__(self, variable: Optional[Symbol] = None) -> None:
        self.variable: Final[Optional[Symbol]] = variable
        self.forward: Final[dict[Expr, Dummy]] = {}
        self.back: Final[dict[Basic, Basic]] = {}

    def hide(self, e: Expr) -> Expr:
        if isinstance(e, (Rational, Symbol)):
            return e
        if isinstance(e, Add):
            return add(*[self.hide(a) for a in e.args])
        if isinstance(e, Mul):
            return mul(*[self.hide(a) for a in e.args])
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            return pow(self.hide(e.base), e.exp)
        if e.has(self.variable) if self.variable is not None else e.free_symbols:
            return e
        if isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.p != 1:
            # a**(p/q) is (a**(1/q))**p, as SymPy's generators are
            return pow(self._placeholder(pow(e.base, Rational(1, e.exp.q))), Integer(e.exp.p))
        return self._placeholder(e)

    def _placeholder(self, e: Expr) -> Expr:
        found = self.forward.get(e)
        if found is None:
            found = _fresh('c')
            self.forward[e] = found
            self.back[found] = e
        return found

    def restore(self, e: Expr) -> Expr:
        if not self.back:
            return e
        return _expr(e._xreplace_evaluated(self.back))


def _coefficients(e: Expr, s: Symbol) -> Optional[dict[int, Expr]]:
    """The coefficients of the polynomial ``e`` in ``s`` by degree, read
    from its expansion (``None`` when ``e`` is not a polynomial in
    ``s``); the zero coefficients are left out."""
    collected: dict[int, list[Expr]] = {}
    for term in Add.make_args(expand(e)):
        if term == 0:
            continue
        coefficient, power = term.as_independent(s, as_Add=False)
        if power == 1:
            degree = 0
        elif power == s:
            degree = 1
        elif isinstance(power, Pow) and power.base == s and isinstance(power.exp, Integer) and power.exp.p > 0:
            degree = power.exp.p
        else:
            return None
        collected.setdefault(degree, []).append(coefficient)
    result: dict[int, Expr] = {}
    for degree, parts in collected.items():
        total = add(*parts)
        if total != 0:
            result[degree] = total
    return result


def _factor_list(e: Expr, s: Symbol) -> Optional[tuple[Expr, list[tuple[Expr, int]]]]:
    """``factor_list(e, s)`` over the integers and the polynomial rings of
    the parameters, the irrational constants held by placeholders;
    ``None`` when the native factorisation does not take ``e``."""
    hidden = _Placeholders(s)
    try:
        coefficient, factors = factor_list(hidden.hide(e), s)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    result: list[tuple[Expr, int]] = []
    for factor_, multiplicity in factors:
        if not isinstance(multiplicity, Integer):
            return None
        result.append((hidden.restore(factor_), multiplicity.p))
    return (hidden.restore(coefficient), result)


# ---------------------------------------------------------------------------
# The number field of the algebraic constants

#: the largest degree of the number field of the constants (beyond it
#: they are independent symbols)
_MAX_FIELD_DEGREE = 32


def _algebraic(atom: Expr) -> Optional[Algebraic]:
    """The algebraic number ``atom`` (``I`` or a radical ``r**(p/q)`` of a
    rational number), checked against its numerical value; ``None`` for
    another constant."""
    value: Optional[Algebraic] = None
    if atom == I:
        value = Algebraic.imaginary_unit()
    elif isinstance(atom, Pow) and isinstance(atom.base, Rational) and isinstance(atom.exp, Rational) \
            and atom.exp.q > 1:
        base = Algebraic.from_rational(Fraction(atom.base.p, atom.base.q))
        value = base.nth_root(atom.exp.q)**atom.exp.p
    if value is None:
        return None
    numeric = numeric_value(atom, 100)
    if numeric is None or abs(complex(value) - complex(numeric)) > 1e-9 * (1 + abs(complex(numeric))):
        return None
    return value


def _horner(coefficients: Sequence[Fraction], point: list[Fraction], K: AlgebraicField) -> list[Fraction]:
    """The polynomial (rational coefficients, highest degree first) at the
    element ``point`` of ``K``."""
    result = K.zero
    for c in coefficients:
        result = K.add(K.mul(result, point), K.from_rational(Fraction(c)))
    return result


class _NumberField:
    """``QQ(theta)`` generated by algebraic constants, each one an element
    of the field (:attr:`coordinates`) and ``theta`` an expression in
    them (:attr:`theta_expr`, ``a_1 + c_2 a_2 + ...``, the primitive
    elements of
    :func:`~sympy_extras.polys.numberfields.qqbar.primitive_element`);
    ``ArithmeticError`` beyond :data:`_MAX_FIELD_DEGREE`."""

    __slots__ = ('theta', 'field', 'theta_expr', 'coordinates', '_powers')

    def __init__(self, atoms: Sequence[Expr], values: Sequence[Algebraic]) -> None:
        theta = _fresh('theta')
        self.theta: Final[Dummy] = theta
        gamma = values[0]
        gamma_expr = atoms[0]
        coordinates: list[list[Fraction]] = [[Fraction(1), Fraction(0)]]
        for atom, value in zip(atoms[1:], values[1:]):
            new, p, q = primitive_element(gamma, value)
            if new.degree > _MAX_FIELD_DEGREE:
                raise ArithmeticError('the field of the constants is too large')
            K = AlgebraicField([Fraction(c, new.minpoly[0]) for c in new.minpoly], theta)
            gamma_in_new = _horner(p, K.alpha, K)
            coordinates = [_horner(c, gamma_in_new, K) for c in coordinates] + [_horner(q, K.alpha, K)]
            c = next((k for k in range(1, 4 * gamma.degree * value.degree + 2) if gamma + k * value == new), 0)
            if c == 0:
                raise ArithmeticError('no primitive element of the expected form')
            gamma, gamma_expr = new, gamma_expr + c * atom
        self.field: Final[AlgebraicField] = AlgebraicField([Fraction(c, gamma.minpoly[0]) for c in gamma.minpoly],
                                                           theta)
        self.theta_expr: Final[Expr] = gamma_expr
        self.coordinates: Final[dict[Expr, list[Fraction]]] = dict(zip(atoms, coordinates))
        #: the powers of theta expanded in the constants, as the rational
        #: coefficients of their terms
        self._powers: Final[list[dict[Expr, Fraction]]] = []

    def _power(self, k: int) -> dict[Expr, Fraction]:
        while len(self._powers) <= k:
            terms: dict[Expr, Fraction] = {}
            for term in Add.make_args(expand(self.theta_expr**len(self._powers))):
                c, rest = term.as_coeff_Mul()
                if not isinstance(c, Rational):
                    c, rest = Integer(1), term
                terms[rest] = terms.get(rest, Fraction(0)) + Fraction(c.p, c.q)
            self._powers.append(terms)
        return self._powers[k]

    def expression(self, element: list[Fraction]) -> Expr:
        """An element of the field written in the constants (expanded)."""
        n = len(element) - 1
        terms: dict[Expr, Fraction] = {}
        for i, c in enumerate(element):
            if c:
                for term, d in self._power(n - i).items():
                    terms[term] = terms.get(term, Fraction(0)) + c * d
        return add(*[Rational(c.numerator, c.denominator) * term for term, c in terms.items() if c])


#: the number fields of the constants met, by their generators
_FIELDS: dict[tuple[Expr, ...], Optional[_NumberField]] = {}


def _number_field(atoms: Sequence[Expr]) -> Optional[_NumberField]:
    """The number field of the constants ``atoms``, remembered; ``None``
    when one of them is not an algebraic number this module knows or the
    field is too large."""
    key = tuple(atoms)
    if key in _FIELDS:
        return _FIELDS[key]
    values: list[Algebraic] = []
    field: Optional[_NumberField] = None
    for atom in atoms:
        value = _algebraic(atom)
        if value is None:
            break
        values.append(value)
    if atoms and len(values) == len(atoms):
        try:
            field = _NumberField(atoms, values)
        except ArithmeticError:
            field = None
    if len(_FIELDS) > 64:
        _FIELDS.clear()
    _FIELDS[key] = field
    return field


# ---------------------------------------------------------------------------
# The fields of constants

class Constants(Generic[T]):
    """A field ``K`` of constants: the typed ``domain`` and the
    translation of expressions into its elements (:meth:`element`) and
    back (:meth:`expression`)."""

    def __init__(self, domain: Domain[T]) -> None:
        self.domain: Final[Domain[T]] = domain
        self._memo: Final[dict[Expr, T]] = {}
        self._refused: Final[set[Expr]] = set()

    def rational(self, q: Fraction) -> T:
        raise NotImplementedError

    def generator(self, e: Expr) -> Optional[T]:
        """The element of an expression which the field takes whole (a
        symbol, a constant), ``None`` for another expression."""
        return None

    def expression(self, a: T) -> Expr:
        """The element as an expression, whose element is kept: the
        values written here are read again by the next step of the
        reduction (half of the time of a reduction with a parameter went
        into the two translations)."""
        e = self._expression(a)
        self._memo.setdefault(e, a)
        return e

    def _expression(self, a: T) -> Expr:
        raise NotImplementedError

    def integral_forms(self) -> bool:
        """Whether the linear factors ``s - p`` are written with integer
        coefficients, ``alpha*s + beta`` (as the factorisation of an
        expression writes them)."""
        return False

    def element(self, e: Expr) -> Optional[T]:
        """``e`` as an element of the field, ``None`` when it is not one
        (or a denominator vanishes)."""
        if e in self._refused:
            return None
        try:
            return self.convert(e)
        except _FAILURES:
            self._refused.add(e)
            return None

    def compact(self) -> bool:
        """Whether the reduced forms of the field are the short ones (a
        number field, one parameter). Over several symbols the reduced
        form is one fraction, larger than the nested forms it comes
        from."""
        return True

    def related(self) -> bool:
        """Whether the generators of the field satisfy relations (an
        algebraic number, a radical): the values are then collected in
        the reduced forms, when these are the short ones. In a field of
        independent symbols the values stay as the reduction builds
        them."""
        return False

    def convert(self, e: Expr) -> T:
        """:meth:`element`, raising ``ValueError`` (``ZeroDivisionError``
        for a vanishing denominator)."""
        found = self._memo.get(e)
        if found is None:
            found = self._convert(e)
            self._memo[e] = found
        return found

    def _convert(self, e: Expr) -> T:
        K = self.domain
        if isinstance(e, Rational):
            return self.rational(Fraction(e.p, e.q))
        generator = self.generator(e)
        if generator is not None:
            return generator
        if isinstance(e, Add):
            total = K.zero
            for a in Add.make_args(e):
                total = K.add(total, self.convert(a))
            return total
        if isinstance(e, Mul):
            product = K.one
            for a in Mul.make_args(e):
                product = K.mul(product, self.convert(a))
            return product
        if isinstance(e, Pow):
            exponent = e.exp
            if isinstance(exponent, Integer):
                return self._power(self.convert(e.base), exponent.p)
            if isinstance(exponent, Rational) and exponent.p != 1 and not e.base.free_symbols:
                # a**(p/q) is (a**(1/q))**p
                return self._power(self.convert(pow(e.base, Rational(1, exponent.q))), exponent.p)
        raise ValueError('%s is not an element of %s' % (e, K.name))

    def _power(self, base: T, n: int) -> T:
        K = self.domain
        return K.pow(base, n) if n >= 0 else K.pow(K.invert(base), -n)

    def polynomial(self, f: Sequence[T], s: Symbol) -> Expr:
        """The polynomial with the coefficients ``f`` (highest degree
        first) as an expression in ``s``."""
        n = len(f) - 1
        terms: list[Expr] = []
        for i, c in enumerate(f):
            if not self.domain.is_zero(c):
                terms.append(self.expression(c) * s**(n - i))
        return add(*terms) if terms else Integer(0)

    def number(self, a: T) -> Optional[Fraction]:
        """The element as a rational number, ``None`` when it is not one
        (or the field does not tell)."""
        return None

    def fraction(self, a: T) -> Optional[tuple[list[Fraction], list[Fraction]]]:
        """The element as a quotient of two polynomials with rational
        coefficients in the one parameter of the field, ``None`` when it
        is not one (or the field does not tell)."""
        return None

    def critical(self, a: T) -> Optional[list[list[Fraction]]]:
        """For a field of functions of one real parameter: polynomials
        with rational coefficients in the parameter whose real roots
        hold every point at which the element ``a`` (not zero) vanishes
        or is not defined, or a square root of the field is not that of
        a positive number. ``None`` when the field is not of this kind."""
        return None

    def linear_roots(self, f: list[T]) -> list[T]:
        """Roots in the field of the polynomial ``f`` (those which the
        factorisation at hand finds: the caller divides by them). Here
        from the factorisation of the expression with the constants as
        symbols."""
        s = _fresh('s')
        factored = _factor_list(self.polynomial(f, s), s)
        if factored is None:
            return []
        found: list[T] = []
        for factor_, _multiplicity in factored[1]:
            if not factor_.has(s):
                continue
            coefficients = _coefficients(factor_, s)
            if coefficients is None or max(coefficients) != 1:
                continue
            root = self.element(-coefficients.get(0, Integer(0)) / coefficients[1])
            if root is not None:
                found.append(root)
        return found


class RationalConstants(Constants[Fraction]):
    """The rational numbers."""

    def __init__(self) -> None:
        super().__init__(QQ)

    def rational(self, q: Fraction) -> Fraction:
        return q

    def _expression(self, a: Fraction) -> Expr:
        return Rational(a.numerator, a.denominator)

    def integral_forms(self) -> bool:
        return True

    def number(self, a: Fraction) -> Optional[Fraction]:
        return a

    def linear_roots(self, f: list[Fraction]) -> list[Fraction]:
        _, factors = dup_qq_factor(f, QQ)
        return [-g[1] / g[0] for g, _multiplicity in factors if len(g) == 2]


class AlgebraicConstants(Constants[list[Fraction]]):
    """The number field of algebraic constants (radicals of rational
    numbers, ``I``)."""

    def __init__(self, field: _NumberField) -> None:
        super().__init__(field.field)
        self.number_field: Final[_NumberField] = field
        self.field: Final[AlgebraicField] = field.field

    def related(self) -> bool:
        return True

    def rational(self, q: Fraction) -> list[Fraction]:
        return self.field.from_rational(q)

    def generator(self, e: Expr) -> Optional[list[Fraction]]:
        return self.number_field.coordinates.get(e)

    def _expression(self, a: list[Fraction]) -> Expr:
        return self.number_field.expression(a)

    def linear_roots(self, f: list[list[Fraction]]) -> list[list[Fraction]]:
        K = self.field
        _, factors = dup_ext_factor(f, K)
        return [K.neg(K.exquo(g[1], g[0])) for g, _multiplicity in factors if len(g) == 2]


class RootConstants(Constants[list[Fraction]]):
    """``QQ(r)`` for a symbol ``r`` standing for a root of the monic
    irreducible polynomial ``minimal`` (dense, highest degree first):
    the real root of a cubic under the square root."""

    def __init__(self, symbol: Symbol, minimal: list[Fraction]) -> None:
        field = AlgebraicField(minimal, symbol)
        super().__init__(field)
        self.symbol: Final[Symbol] = symbol
        self.field: Final[AlgebraicField] = field

    def related(self) -> bool:
        return True

    def rational(self, q: Fraction) -> list[Fraction]:
        return self.field.from_rational(q)

    def generator(self, e: Expr) -> Optional[list[Fraction]]:
        return self.field.alpha if e == self.symbol else None

    def _expression(self, a: list[Fraction]) -> Expr:
        return self.field.to_expr(a)

    def linear_roots(self, f: list[list[Fraction]]) -> list[list[Fraction]]:
        K = self.field
        _, factors = dup_ext_factor(f, K)
        return [K.neg(K.exquo(g[1], g[0])) for g, _multiplicity in factors if len(g) == 2]


class SymbolConstants(Constants[SparseFracElement[Fraction]]):
    """``QQ(y1, ..., yk)``: the rational functions of the ``generators``,
    symbols and constants which stand for independent variables."""

    def __init__(self, generators: Sequence[Expr]) -> None:
        names = ['y%d' % i for i in range(len(generators))]
        field = SparseFractionField(RationalPolynomialRing(names))
        super().__init__(field)
        self.field: Final[SparseFractionField[Fraction]] = field
        self._generators: Final[dict[Expr, SparseFracElement[Fraction]]] = dict(zip(generators, field.gens))
        self._written: Final[dict[SparseFracElement[Fraction], Expr]] = {}

    def rational(self, q: Fraction) -> SparseFracElement[Fraction]:
        return self.field.convert(q, QQ)

    def generator(self, e: Expr) -> Optional[SparseFracElement[Fraction]]:
        return self._generators.get(e)

    def _expression(self, a: SparseFracElement[Fraction]) -> Expr:
        found = self._written.get(a)
        if found is None:
            found = self._polynomial(a.numer)
            if not self.field.ring.is_one(a.denom):
                found = mul(found, pow(self._polynomial(a.denom), Integer(-1)))
            self._written[a] = found
        return found

    def _polynomial(self, f: PolyElement[Fraction]) -> Expr:
        generators = list(self._generators)
        return add(*[mul(Rational(c.numerator, c.denominator),
                         *[pow(generators[i], Integer(k)) for i, k in enumerate(monomial) if k])
                     for monomial, c in f.terms.items()])

    def compact(self) -> bool:
        return len(self._generators) <= 1

    def integral_forms(self) -> bool:
        return True


class FunctionConstants(Constants[FracElement[T]], Generic[T]):
    """``K(r)``: the rational functions of the symbol ``variable`` over
    the field ``base``."""

    def __init__(self, base: Constants[T], variable: Symbol) -> None:
        field = FractionField(PolynomialRing(base.domain, variable.name))
        super().__init__(field)
        self.base: Final[Constants[T]] = base
        self.variable: Final[Symbol] = variable
        self.field: Final[FractionField[T]] = field

    def lift(self, c: T) -> FracElement[T]:
        K = self.base.domain
        return FracElement([] if K.is_zero(c) else [c], [K.one])

    def rational(self, q: Fraction) -> FracElement[T]:
        return self.lift(self.base.rational(q))

    def _convert(self, e: Expr) -> FracElement[T]:
        if e == self.variable:
            K = self.base.domain
            return FracElement([K.one, K.zero], [K.one])
        if self.variable not in e.free_symbols:
            return self.lift(self.base.convert(e))
        return super()._convert(e)

    def compact(self) -> bool:
        return self.base.compact()

    def related(self) -> bool:
        return self.base.related()

    def fraction(self, a: FracElement[T]) -> Optional[tuple[list[Fraction], list[Fraction]]]:
        found: list[list[Fraction]] = []
        for polynomial in (a.numer, a.denom):
            coefficients: list[Fraction] = []
            for c in polynomial:
                q = self.base.number(c)
                if q is None:
                    return None
                coefficients.append(q)
            found.append(coefficients)
        return (found[0], found[1])

    def critical(self, a: FracElement[T]) -> Optional[list[list[Fraction]]]:
        # the zeros and the poles: the roots of the numerator and of the
        # denominator, when the coefficients are rational numbers
        found = self.fraction(a)
        return None if found is None else [found[0], found[1]]

    def _expression(self, a: FracElement[T]) -> Expr:
        numerator = self.base.polynomial(a.numer, self.variable)
        if len(a.denom) == 1 and self.base.domain.is_one(a.denom[0]):
            return numerator
        return numerator / self.base.polynomial(a.denom, self.variable)


class RadicalConstants(Constants[list[T]], Generic[T]):
    """``K[A]/(A**2 - N)``: the field ``base`` with the square root ``A``
    (a symbol) of its element ``square``."""

    def __init__(self, base: Constants[T], symbol: Symbol, square: T) -> None:
        K = base.domain
        field = QuotientField(K, [K.one, K.zero, K.neg(square)])
        super().__init__(field)
        self.base: Final[Constants[T]] = base
        self.symbol: Final[Symbol] = symbol
        self.square: Final[T] = square
        self.field: Final[QuotientField[T]] = field

    def critical(self, a: list[T]) -> Optional[list[list[Fraction]]]:
        # u + v A vanishes where its norm u**2 - v**2 N does; it is
        # defined where u and v are, and A is the root where N > 0
        K = self.base.domain
        u = a[-1] if a else K.zero
        v = a[-2] if len(a) > 1 else K.zero
        first, second, square = self.base.fraction(u), self.base.fraction(v), self.base.fraction(self.square)
        if first is not None and second is not None and square is not None:
            # over the functions of the parameter: the numerator of the
            # norm over the product of the denominators, which takes no
            # greatest common divisor
            (p, d), (q, e), (n, m) = first, second, square
            numerator = dup_sub(dup_mul(dup_mul(p, p, QQ), dup_mul(dup_mul(e, e, QQ), m, QQ), QQ),
                                dup_mul(dup_mul(q, q, QQ), dup_mul(dup_mul(d, d, QQ), n, QQ), QQ), QQ)
            return [numerator, d, e, n, m]
        norm = K.sub(K.mul(u, u), K.mul(K.mul(v, v), self.square))
        found: list[list[Fraction]] = []
        for part in (norm, u, v, self.square):
            if K.is_zero(part):
                continue
            below = self.base.critical(part)
            if below is None:
                return None
            found.extend(below)
        return found

    def rational(self, q: Fraction) -> list[T]:
        return self.field.from_ground(self.base.rational(q))

    def _convert(self, e: Expr) -> list[T]:
        if e == self.symbol:
            return self.field.generator
        if self.symbol not in e.free_symbols:
            return self.field.from_ground(self.base.convert(e))
        return super()._convert(e)

    def compact(self) -> bool:
        return self.base.compact()

    def related(self) -> bool:
        return True

    def _expression(self, a: list[T]) -> Expr:
        return self.base.polynomial(a, self.symbol)


# ---------------------------------------------------------------------------
# Partial fractions

class Decomposition(Generic[T]):
    """The partial fractions of a rational function over a field: the
    polynomial part (dense, highest degree first) and for each pole ``p``
    the numerators ``[c_1, ..., c_k]`` of ``c_j/(s - p)**j``."""

    __slots__ = ('polynomial', 'poles')

    def __init__(self, polynomial: list[T], poles: list[tuple[T, list[T]]]) -> None:
        self.polynomial: Final[list[T]] = polynomial
        self.poles: Final[list[tuple[T, list[T]]]] = poles


def decompose(K: Domain[T], numerator: list[T], denominator: list[T],
              roots: Sequence[tuple[T, int]]) -> Decomposition[T]:
    """The partial fractions of ``numerator/denominator`` (dense
    polynomials over the field ``K``) whose denominator is a constant
    times the product of ``(s - p)**k`` over the ``roots`` ``(p, k)``: the
    numerator of ``1/(s - p)**(k - n)`` is the ``n``-th Taylor coefficient
    at ``p`` of the function times ``(s - p)**k``, the quotient of two
    power series; the polynomial part is the quotient of the division.

    >>> from fractions import Fraction
    >>> from sympy_extras.polys.domains import QQ
    >>> from sympy_extras.integrals._ellipticfractions import decompose
    >>> one = Fraction(1)
    >>> parts = decompose(QQ, [one], [one, -one, 0 * one, 0 * one], [(0 * one, 2), (one, 1)])   # 1/(s**2 (s - 1))
    >>> [(str(p), [str(c) for c in numerators]) for p, numerators in parts.poles]
    [('0', ['-1', '-1']), ('1', ['1'])]
    """
    polynomial = dup_div(numerator, denominator, K)[0]
    poles: list[tuple[T, list[T]]] = []
    for p, k in roots:
        cofactor = dup_div(denominator, dup_pow([K.one, K.neg(p)], k, K), K)[0]
        # ascending coefficients of the numerator and of the cofactor in u = s - p
        A = list(reversed(dup_shift(numerator, p, K)))
        B = list(reversed(dup_shift(cofactor, p, K)))
        inverse = K.invert(B[0])
        taylor: list[T] = []
        for n in range(k):
            term = A[n] if n < len(A) else K.zero
            for j in range(1, min(n, len(B) - 1) + 1):
                term = K.sub(term, K.mul(B[j], taylor[n - j]))
            taylor.append(K.mul(term, inverse))
        poles.append((p, [taylor[k - j] for j in range(1, k + 1)]))
    return Decomposition(polynomial, poles)


class PartialFractions:
    """The partial fractions of a rational function of ``s`` whose
    denominator splits into linear factors: the polynomial part by
    degree, and for each factor ``alpha s + beta`` the numerators of its
    powers, ``{k: c}`` for ``c/(alpha s + beta)**k``."""

    __slots__ = ('polynomial', 'poles')

    def __init__(self, polynomial: dict[int, Expr], poles: list[tuple[Expr, Expr, dict[int, Expr]]]) -> None:
        self.polynomial: Final[dict[int, Expr]] = polynomial
        self.poles: Final[list[tuple[Expr, Expr, dict[int, Expr]]]] = poles


class CosineParts:
    """The even and the odd part of a rational function ``G(t)`` in
    ``s = 1 - t**2``, ``G(t) = 2 Q_e(s) + 2 t Q_o(s)``, and the ends
    ``t = 1``, ``t = -1`` at which ``G`` has a pole. ``mirrors`` are the
    pairs ``(1 - tau**2, tau)`` of the points ``tau`` given to
    :meth:`Fractions.cosine_parts` at which ``G`` has a pole and has
    none at ``-tau``: the parts both have the pole ``s = 1 - tau**2``,
    which on the side of ``-tau`` is not one of ``G``."""

    __slots__ = ('even', 'odd', 'poles', 'mirrors')

    def __init__(self, even: Expr, odd: Expr, poles: list[Expr],
                 mirrors: Optional[list[tuple[Expr, Expr]]] = None) -> None:
        self.even: Final[Expr] = even
        self.odd: Final[Expr] = odd
        self.poles: Final[list[Expr]] = poles
        self.mirrors: Final[list[tuple[Expr, Expr]]] = [] if mirrors is None else mirrors


class Fractions:
    """The rational functions of the variable ``s`` over a field of
    constants, on expressions: what the reduction of an elliptic
    integral asks of the field (:func:`constant_field` makes one).
    :attr:`failed` tells that a computation was given up for what the
    field is and not for what the function is: on a division by zero or
    by a zero divisor (the square of a radical was a square in the
    field), or on a denominator whose roots were not found (over
    radicals they are looked for among the candidates and the factors of
    the reduced forms): the caller may try a field in which the radicals
    are independent symbols."""

    def __init__(self) -> None:
        self.failed: bool = False

    def normal(self, e: Expr) -> Expr:
        """The constant ``e`` in the reduced form of the field (``e``
        itself when it is not an element)."""
        raise NotImplementedError

    def is_zero(self, e: Expr) -> Optional[bool]:
        """Whether the constant ``e`` vanishes (``None`` when it is not
        an element of the field)."""
        raise NotImplementedError

    def collect(self, e: Expr) -> Expr:
        """``e``, a polynomial in functions of the constants (elliptic
        integrals, square roots, logarithms) with coefficients in the
        field, as the sum of the products of these functions with their
        coefficients in reduced form (``e`` itself over a field whose
        reduced forms are not the short ones)."""
        raise NotImplementedError

    def add_candidates(self, points: Sequence[Expr]) -> None:
        """Constants among which the poles of the functions are looked
        for first."""
        raise NotImplementedError

    def partial_fractions(self, Q: Expr) -> Optional[PartialFractions]:
        """The partial fractions of ``Q(s)``, ``None`` when ``Q`` is not
        a rational function over the field or its denominator does not
        split into linear factors over it."""
        raise NotImplementedError

    def has_pole(self, Q: Expr, point: Expr) -> Optional[bool]:
        """Whether ``Q(s)`` has a pole at ``s = point`` (``None`` when
        ``Q`` is not a rational function over the field)."""
        raise NotImplementedError

    def pole_reduction(self, W: Expr, alpha: Expr, beta: Expr, k: int) -> Optional[tuple[Expr, Expr]]:
        """``(N(p), (N - N(p))/D**k)`` for ``D = alpha s + beta``, its
        root ``p`` and ``N = W' D - 2 (k - 1) alpha W`` with the
        polynomial ``W(s)``."""
        raise NotImplementedError

    def root_reduction(self, W: Expr, alpha: Expr, beta: Expr, k: int) -> Optional[tuple[Expr, Expr]]:
        """``(N(p), (N - N(p))/D**k)`` for ``D = alpha s + beta`` with the
        root ``p``, a simple root of the polynomial ``W(s)``, and ``N = W'
        - 2 k alpha W/D``; ``None`` when ``p`` is no root of ``W``."""
        raise NotImplementedError

    def poles_of(self, R: Expr, x: Symbol) -> Optional[list[Expr]]:
        """The poles in the field of the rational function ``R(x)`` which
        the field finds (``None`` when ``R`` is not a rational function
        over it)."""
        raise NotImplementedError

    def every_pole_of(self, R: Expr, x: Symbol) -> Optional[list[Expr]]:
        """All the poles of the rational function ``R(x)``, when they are
        in the field; ``None`` when they are not known to be."""
        raise NotImplementedError

    def cosine_parts(self, G: Expr, t: Symbol, points: Sequence[Expr]) -> Optional[CosineParts]:
        """The parts of ``G(t)`` in ``s = 1 - t**2``; the ``points`` are
        values of ``t`` among which the poles of ``G`` are, whose images
        become candidates."""
        raise NotImplementedError


class _Ratio(Generic[T]):
    """``numer/denom`` with dense polynomials over a field, which need
    not be coprime (no greatest common divisor is computed for it)."""

    __slots__ = ('numer', 'denom')

    def __init__(self, numer: list[T], denom: list[T]) -> None:
        self.numer: Final[list[T]] = numer
        self.denom: Final[list[T]] = denom


def _multiplicity(f: list[T], p: T, K: Domain[T]) -> tuple[int, list[T]]:
    """The multiplicity of the root ``p`` of ``f`` and ``f`` without it."""
    multiplicity = 0
    while dup_degree(f) >= 1 and K.is_zero(dup_eval(f, p, K)):
        f = dup_div(f, [K.one, K.neg(p)], K)[0]
        multiplicity += 1
    return multiplicity, f


class _TypedFractions(Fractions, Generic[T]):
    """:class:`Fractions` over the typed field ``constants``. The
    rational functions of the variable are quotients of polynomials
    over the field which are made coprime by dividing by the linear
    factors of the known roots (the candidates), and by a greatest
    common divisor only when a denominator does not split over them:
    the Euclidean algorithm over a field of rational functions is what
    costs."""

    def __init__(self, constants: Constants[T], s: Symbol) -> None:
        super().__init__()
        self.constants: Final[Constants[T]] = constants
        self.s: Final[Symbol] = s
        K = constants.domain
        self._candidates: Final[list[T]] = [K.zero, K.one]
        self._decompositions: Final[dict[Expr, Optional[PartialFractions]]] = {}
        #: the functions of the constants met by :meth:`collect`, numbered
        self._atoms: Final[dict[Expr, int]] = {}
        #: the quotients of polynomials of the expressions this object made
        self._known: Final[dict[Expr, _Ratio[T]]] = {}
        self._ratios: Final[dict[tuple[Symbol, Expr], _Ratio[T]]] = {}
        #: the reductions of the multiple poles and the parts of the
        #: cosine map which were computed (a field is used again for the
        #: same integrand under other relations of its parameter)
        self._reductions: Final[dict[tuple[Expr, Expr, Expr, int], Optional[tuple[Expr, Expr]]]] = {}
        self._parts: Final[dict[tuple[Expr, Symbol, tuple[Expr, ...]], Optional[CosineParts]]] = {}

    def normal(self, e: Expr) -> Expr:
        element = self.constants.element(e)
        return e if element is None else self.constants.expression(element)

    def is_zero(self, e: Expr) -> Optional[bool]:
        element = self.constants.element(e)
        return None if element is None else self.constants.domain.is_zero(element)

    def collect(self, e: Expr) -> Expr:
        if not (self.constants.compact() and self.constants.related()):
            return e
        try:
            terms = self._terms(e)
        except _FAILURES:
            return e
        K = self.constants.domain
        atoms = list(self._atoms)
        parts: list[Expr] = []
        for monomial, c in terms.items():
            if not K.is_zero(c):
                parts.append(mul(self.constants.expression(c), *[atoms[i] for i in monomial]))
        return add(*parts) if parts else Integer(0)

    def _terms(self, e: Expr) -> dict[tuple[int, ...], T]:
        """``e`` as a polynomial in the functions of the constants: the
        coefficients of the products of the functions (their numbers,
        sorted)."""
        constants = self.constants
        K = constants.domain
        element = constants.element(e)
        if element is not None:
            return {(): element}
        result: dict[tuple[int, ...], T] = {}
        if isinstance(e, Add):
            for a in Add.make_args(e):
                for monomial, c in self._terms(a).items():
                    result[monomial] = K.add(result[monomial], c) if monomial in result else c
            return result
        if isinstance(e, Mul):
            result = {(): K.one}
            for a in Mul.make_args(e):
                result = self._product(result, self._terms(a))
            return result
        if isinstance(e, Pow) and isinstance(e.exp, Integer) and 0 < e.exp.p <= 4:
            base = self._terms(e.base)
            result = {(): K.one}
            for _ in range(e.exp.p):
                result = self._product(result, base)
            return result
        index = self._atoms.setdefault(e, len(self._atoms))
        return {(index,): K.one}

    def _product(self, f: dict[tuple[int, ...], T], g: dict[tuple[int, ...], T]) -> dict[tuple[int, ...], T]:
        K = self.constants.domain
        result: dict[tuple[int, ...], T] = {}
        for m1, c1 in f.items():
            for m2, c2 in g.items():
                monomial = tuple(sorted(m1 + m2))
                c = K.mul(c1, c2)
                result[monomial] = K.add(result[monomial], c) if monomial in result else c
        return result

    def add_candidates(self, points: Sequence[Expr]) -> None:
        for point in points:
            element = self.constants.element(point)
            if element is not None:
                self._candidates.append(element)

    # -- quotients of polynomials in a variable ------------------------------

    def _ratio(self, e: Expr, variable: Symbol) -> _Ratio[T]:
        """The rational function ``e`` of ``variable`` as a quotient of
        polynomials over the field, built without greatest common
        divisors (a sum over the denominator which the other divides,
        when one does); ``ValueError`` when ``e`` is not one."""
        key = (variable, e)
        found = self._ratios.get(key)
        if found is None:
            found = self._ratio_of(e, variable)
            self._ratios[key] = found
        return found

    def _ratio_of(self, e: Expr, variable: Symbol) -> _Ratio[T]:
        constants = self.constants
        K = constants.domain
        if variable == self.s and e in self._known:
            return self._known[e]
        if variable not in e.free_symbols:
            return _Ratio(dup_strip([constants.convert(e)], K), [K.one])
        if e == variable:
            return _Ratio([K.one, K.zero], [K.one])
        if isinstance(e, Add):
            total: _Ratio[T] = _Ratio([], [K.one])
            for a in Add.make_args(e):
                total = self._sum(total, self._ratio(a, variable))
            return total
        if isinstance(e, Mul):
            product: _Ratio[T] = _Ratio([K.one], [K.one])
            for a in Mul.make_args(e):
                factor_ = self._ratio(a, variable)
                product = _Ratio(dup_mul(product.numer, factor_.numer, K), dup_mul(product.denom, factor_.denom, K))
            return product
        if isinstance(e, Pow) and isinstance(e.exp, Integer):
            base = self._ratio(e.base, variable)
            n = e.exp.p
            if n >= 0:
                return _Ratio(dup_pow(base.numer, n, K), dup_pow(base.denom, n, K))
            if not base.numer:
                raise ZeroDivisionError('a power of zero')
            return _Ratio(dup_pow(base.denom, -n, K), dup_pow(base.numer, -n, K))
        raise ValueError('%s is not a rational function of %s over %s' % (e, variable, K.name))

    def _sum(self, a: _Ratio[T], b: _Ratio[T]) -> _Ratio[T]:
        K = self.constants.domain
        if not a.numer:
            return b
        if not b.numer:
            return a
        if a.denom == b.denom:
            return _Ratio(dup_add(a.numer, b.numer, K), a.denom)
        small, large = (a, b) if len(a.denom) <= len(b.denom) else (b, a)
        quotient, remainder = dup_div(large.denom, small.denom, K)
        if not remainder:
            return _Ratio(dup_add(dup_mul(small.numer, quotient, K), large.numer, K), large.denom)
        return _Ratio(dup_add(dup_mul(a.numer, b.denom, K), dup_mul(b.numer, a.denom, K), K),
                      dup_mul(a.denom, b.denom, K))

    def _coprime(self, ratio: _Ratio[T], candidates: Sequence[T]) -> tuple[_Ratio[T], Optional[list[tuple[T, int]]]]:
        """The quotient in lowest terms with a monic denominator, and the
        roots of that denominator with their multiplicities when it
        splits over the field (``None`` otherwise): the common linear
        factors at the roots found among the candidates and by the
        field are divided out, and a greatest common divisor is only
        computed when a factor of the denominator is left."""
        constants = self.constants
        K = constants.domain
        numer, denom = ratio.numer, ratio.denom
        if not numer:
            return _Ratio([], [K.one]), []
        roots: list[tuple[T, int]] = []
        rest = denom
        stage = 0
        while True:
            points: Sequence[T]
            before = dup_degree(rest)
            if stage == 0:
                points = candidates
            elif before < 1:
                break
            elif stage == 1:
                # (again while it finds roots: over a field with radicals
                # the factorisation reads the reduced forms, in which a
                # product of factors may show one of them only)
                points = constants.linear_roots(rest)
            elif stage == 2:
                # a factor is left: in lowest terms it may be gone
                common = dup_gcd(numer, rest, K)
                if dup_degree(common) < 1:
                    break
                numer = dup_div(numer, common, K)[0]
                denom = dup_div(denom, common, K)[0]
                rest = dup_div(rest, common, K)[0]
                points = constants.linear_roots(rest) if dup_degree(rest) >= 1 else []
            else:
                break
            for p in points:
                if any(K.is_zero(K.sub(p, q)) for q, _ in roots):
                    continue
                order, rest = _multiplicity(rest, p, K)
                if not order:
                    continue
                shared, without = _multiplicity(numer, p, K)
                shared = min(shared, order)
                if shared:
                    linear = dup_pow([K.one, K.neg(p)], shared, K)
                    numer = dup_div(numer, linear, K)[0]
                    denom = dup_div(denom, linear, K)[0]
                if order > shared:
                    roots.append((p, order - shared))
            if stage != 1 or dup_degree(rest) == before:
                stage += 1
        inverse = K.invert(denom[0])
        reduced = _Ratio(dup_mul_ground(numer, inverse, K), dup_mul_ground(denom, inverse, K))
        return reduced, (roots if dup_degree(rest) < 1 else None)

    def _expression(self, ratio: _Ratio[T], variable: Symbol) -> Expr:
        constants = self.constants
        numerator = constants.polynomial(ratio.numer, variable)
        if len(ratio.denom) == 1 and constants.domain.is_one(ratio.denom[0]):
            return numerator
        return numerator / constants.polynomial(ratio.denom, variable)

    def _remember(self, ratio: _Ratio[T]) -> Expr:
        """The expression in ``s`` of a quotient, which is read back as
        that quotient."""
        e = self._expression(ratio, self.s)
        self._known[e] = ratio
        return e

    # -- the interface ---------------------------------------------------------

    def partial_fractions(self, Q: Expr) -> Optional[PartialFractions]:
        if Q in self._decompositions:
            return self._decompositions[Q]
        try:
            found = self._partial_fractions(Q)
        except _FAILURES:
            self.failed = True
            found = None
        self._decompositions[Q] = found
        return found

    def _partial_fractions(self, Q: Expr) -> Optional[PartialFractions]:
        constants = self.constants
        K = constants.domain
        q, roots = self._coprime(self._ratio(Q, self.s), self._candidates)
        if roots is None:
            # (the roots may be in the field all the same: over radicals
            # they are found among the candidates and by the factors of
            # the reduced forms only)
            self.failed = True
            return None
        parts = decompose(K, q.numer, q.denom, roots)
        n = len(parts.polynomial) - 1
        polynomial = {n - i: constants.expression(c) for i, c in enumerate(parts.polynomial) if not K.is_zero(c)}
        poles: list[tuple[Expr, Expr, dict[int, Expr]]] = []
        for p, numerators in parts.poles:
            root = constants.expression(p)
            alpha: Expr = Integer(1)
            beta: Expr = -root
            scale = K.one
            if constants.integral_forms():
                # s - n/d as d s - n, the numerators scaled by d**j
                numerator, denominator = root.as_numer_denom()
                d = constants.element(denominator)
                if d is not None and not K.is_one(d):
                    alpha, beta, scale = denominator, -numerator, d
            powers: dict[int, Expr] = {}
            factor_ = K.one
            for j, c in enumerate(numerators, start=1):
                factor_ = K.mul(factor_, scale)
                if not K.is_zero(c):
                    powers[j] = constants.expression(K.mul(c, factor_))
            poles.append((alpha, beta, powers))
        return PartialFractions(polynomial, poles)

    def has_pole(self, Q: Expr, point: Expr) -> Optional[bool]:
        p = self.constants.element(point)
        if p is None:
            return None
        try:
            q = self._ratio(Q, self.s)
            K = self.constants.domain
            return _multiplicity(q.denom, p, K)[0] > _multiplicity(q.numer, p, K)[0]
        except _FAILURES:
            return None

    def pole_reduction(self, W: Expr, alpha: Expr, beta: Expr, k: int) -> Optional[tuple[Expr, Expr]]:
        key = (W, alpha, beta, k)
        if key in self._reductions:
            return self._reductions[key]
        found: Optional[tuple[Expr, Expr]]
        try:
            found = self._pole_reduction(W, alpha, beta, k)
        except _FAILURES:
            self.failed = True
            found = None
        self._reductions[key] = found
        return found

    def root_reduction(self, W: Expr, alpha: Expr, beta: Expr, k: int) -> Optional[tuple[Expr, Expr]]:
        constants = self.constants
        K = constants.domain
        try:
            w = self._ratio(W, self.s)
            if not (len(w.denom) == 1 and K.is_one(w.denom[0])):
                return None
            a, b = constants.convert(alpha), constants.convert(beta)
            D = dup_strip([a, b], K)
            pole = K.neg(K.exquo(b, a))
            if not K.is_zero(dup_eval(w.numer, pole, K)):
                return None
            N = dup_sub(dup_diff(w.numer, 1, K),
                        dup_mul_ground(dup_div(w.numer, D, K)[0], K.mul(K.from_int(2 * k), a), K), K)
            leading = dup_eval(N, pole, K)
            quotient = dup_div(dup_sub(N, dup_strip([leading], K), K), D, K)[0]
            inverse = K.invert(K.pow(a, k - 1))
            rest = _Ratio(dup_mul_ground(quotient, inverse, K), dup_pow([K.one, K.neg(pole)], k - 1, K))
            return (constants.expression(leading), self._remember(rest))
        except _FAILURES:
            self.failed = True
            return None

    def _pole_reduction(self, W: Expr, alpha: Expr, beta: Expr, k: int) -> Optional[tuple[Expr, Expr]]:
        constants = self.constants
        K = constants.domain
        w = self._ratio(W, self.s)
        if not (len(w.denom) == 1 and K.is_one(w.denom[0])):
            return None
        a, b = constants.convert(alpha), constants.convert(beta)
        D = dup_strip([a, b], K)
        N = dup_sub(dup_mul(dup_diff(w.numer, 1, K), D, K),
                    dup_mul_ground(w.numer, K.mul(K.from_int(2 * (k - 1)), a), K), K)
        pole = K.neg(K.exquo(b, a))
        if not any(K.is_zero(K.sub(pole, q)) for q in self._candidates):
            # (what is left has this pole, which the factorisation over
            # a field with radicals may not find again)
            self._candidates.append(pole)
        leading = dup_eval(N, pole, K)
        # N - N(p) vanishes at the root p of D: one power of D goes
        quotient = dup_div(dup_sub(N, dup_strip([leading], K), K), D, K)[0]
        inverse = K.invert(K.pow(a, k - 1))
        rest = _Ratio(dup_mul_ground(quotient, inverse, K), dup_pow([K.one, K.neg(pole)], k - 1, K))
        return (constants.expression(leading), self._remember(rest))

    def poles_of(self, R: Expr, x: Symbol) -> Optional[list[Expr]]:
        constants = self.constants
        try:
            r = self._ratio(R, x)
        except _FAILURES:
            return None
        if dup_degree(r.denom) < 1:
            return []
        try:
            return [constants.expression(p) for p in constants.linear_roots(r.denom)]
        except _FAILURES:
            return []

    def every_pole_of(self, R: Expr, x: Symbol) -> Optional[list[Expr]]:
        constants = self.constants
        K = constants.domain
        try:
            rest = self._ratio(R, x).denom
            found: list[Expr] = []
            if dup_degree(rest) >= 1:
                for p in constants.linear_roots(rest):
                    multiplicity, rest = _multiplicity(rest, p, K)
                    if multiplicity:
                        found.append(constants.expression(p))
            return None if dup_degree(rest) >= 1 else found
        except _FAILURES:
            return None

    def cosine_parts(self, G: Expr, t: Symbol, points: Sequence[Expr]) -> Optional[CosineParts]:
        key = (G, t, tuple(points))
        if key in self._parts:
            return self._parts[key]
        found: Optional[CosineParts]
        try:
            found = self._cosine_parts(G, t, points)
        except _FAILURES:
            self.failed = True
            found = None
        self._parts[key] = found
        return found

    def _cosine_parts(self, G: Expr, t: Symbol, points: Sequence[Expr]) -> Optional[CosineParts]:
        constants = self.constants
        K = constants.domain
        images: list[T] = [K.one, K.neg(K.one)]
        for point in points:
            tau = constants.element(point)
            if tau is not None:
                images.append(tau)
                self._candidates.append(K.sub(K.one, K.mul(tau, tau)))
        g, _ = self._coprime(self._ratio(G, t), images)
        mirrored = dup_mirror(g.denom, K)
        numerator = dup_mul(g.numer, mirrored, K)
        denominator = dup_mul(g.denom, mirrored, K)
        half = constants.rational(Fraction(1, 2))
        # the coefficients by increasing degree in t; in w = t**2 the even
        # ones are the even part, the odd ones the odd part over t
        ascending = list(reversed(numerator))
        below = list(reversed(denominator))
        if any(not K.is_zero(c) for c in below[1::2]):
            return None
        parts: list[list[T]] = []
        for coefficients in (ascending[0::2], ascending[1::2], below[0::2]):
            in_w = dup_strip(list(reversed(coefficients)), K)
            # w = 1 - s
            parts.append(dup_mirror(dup_shift(in_w, K.one, K), K))
        even, _ = self._coprime(_Ratio(dup_mul_ground(parts[0], half, K), parts[2]), self._candidates)
        odd, _ = self._coprime(_Ratio(dup_mul_ground(parts[1], half, K), parts[2]), self._candidates)
        ends: list[Expr] = [end for end, value in ((Integer(1), K.one), (Integer(-1), K.neg(K.one)))
                            if K.is_zero(dup_eval(g.denom, value, K))]
        mirrors: list[tuple[Expr, Expr]] = []
        for tau in images[2:]:
            if K.is_zero(dup_eval(g.denom, tau, K)) and not K.is_zero(dup_eval(g.denom, K.neg(tau), K)):
                mirrors.append((constants.expression(K.sub(K.one, K.mul(tau, tau))), constants.expression(tau)))
        return CosineParts(self._remember(even), self._remember(odd), ends, mirrors)


# ---------------------------------------------------------------------------
# Signs on an interval of one parameter

#: the answers of :func:`sign_on_interval` besides the signs 1, -1 and 0
VARIES: Final[int] = 2

#: the width below which the roots are refined, the least modulus of a
#: value which is not a zero, and the working precision (bits)
_ROOT_WIDTH: Final[Fraction] = Fraction(1, 10**45)
_LEAST: Final[float] = 1e-25
_SIGN_PRECISION: Final[int] = 240


def _critical_of(base: Constants[T], radicals: Sequence[tuple[Symbol, Expr]],
                 e: Expr) -> Optional[tuple[bool, list[list[Fraction]]]]:
    """Whether ``e`` is zero in the field ``base`` with the square roots
    ``radicals`` adjoined in turn, and its critical polynomials
    (:meth:`Constants.critical`); ``None`` when it is not an element or
    the field does not give them."""
    if radicals:
        symbol, square = radicals[0]
        below = base.element(square)
        if below is None:
            return None
        return _critical_of(RadicalConstants(base, symbol, below), radicals[1:], e)
    element = base.element(e)
    if element is None:
        return None
    if base.domain.is_zero(element):
        return (True, [])
    found = base.critical(element)
    return None if found is None else (False, found)


def _value_at(e: Expr, parameter: Symbol, point: Fraction, radicals: Sequence[tuple[Symbol, Expr]],
              precision: int = _SIGN_PRECISION) -> Optional[float]:
    """The value of ``e`` at the value ``point`` of the parameter, the
    radicals the positive square roots; ``None`` when it is not a real
    number (a negative square, a pole) or cannot be evaluated."""
    rule: dict[Basic, Basic] = {parameter: Rational(point.numerator, point.denominator)}
    for symbol, square in radicals:
        at = numeric_value(_expr(square._xreplace_evaluated(rule)), precision)
        if at is None or abs(at.imag) > _LEAST or not at.real > _LEAST:
            return None
        rule[symbol] = pow(_expr(square._xreplace_evaluated(rule)), Rational(1, 2))
    try:
        value = numeric_value(_expr(e._xreplace_evaluated(rule)), precision)
    except (ZeroDivisionError, ValueError, ArithmeticError):
        return None
    if value is None or abs(value.imag) > _LEAST:
        return None
    real = float(value.real)
    return real if real == real and abs(real) != float('inf') else None


def _root_expression(factor_: list[Fraction], a: Fraction, b: Fraction) -> Expr:
    """The real root of the irreducible ``factor_`` isolated by ``(a,
    b)`` (a point for a rational root) as an expression: by its index
    among the real roots of the factor."""
    if a == b:
        return Rational(a.numerator, a.denominator)
    x = Symbol('x')
    polynomial = add(*[Rational(c.numerator, c.denominator) * x**(len(factor_) - 1 - i)
                       for i, c in enumerate(factor_) if c])
    return indexed_root(polynomial, x, dup_count_real_roots(factor_, None, a))


def _roots_inside(polynomials: Sequence[list[Fraction]], lower: Optional[Fraction],
                  upper: Optional[Fraction]) -> Optional[list[tuple[Fraction, Fraction, list[Fraction]]]]:
    """The real roots of the ``polynomials`` in the open interval
    ``(lower, upper)``, in increasing order: each with an isolating
    interval of a width below :data:`_ROOT_WIDTH` (a point for a
    rational root) and its irreducible factor, with which it is refined
    (the product of the polynomials has a large degree, its irreducible
    factors small ones)."""
    factors: dict[tuple[Fraction, ...], list[Fraction]] = {}
    for polynomial in polynomials:
        if dup_degree(polynomial) >= 1:
            for factor_, _multiplicity in dup_qq_factor(polynomial, QQ)[1]:
                factors[tuple(factor_)] = factor_
    found: list[tuple[Fraction, Fraction, list[Fraction]]] = []
    for factor_ in factors.values():
        if dup_degree(factor_) == 1:
            root = -factor_[1] / factor_[0]
            if (lower is None or lower < root) and (upper is None or root < upper):
                found.append((root, root, factor_))
            continue
        # (no rational root: the ends are none)
        for a, b in dup_isolate_real_roots_sqf(factor_):
            while a != b and ((lower is not None and a < lower < b) or (upper is not None and a < upper < b)):
                a, b = dup_refine_real_root(factor_, a, b, (b - a) / 2)
            if (upper is not None and a >= upper) or (lower is not None and b <= lower):
                continue
            a, b = dup_refine_real_root(factor_, a, b, _ROOT_WIDTH)
            found.append((a, b, factor_))
    found.sort(key=lambda item: item[0])
    for (_, b, _), (a, _, _) in zip(found[:-1], found[1:]):
        if b >= a:
            return None
    return found


#: the signs found, by the function, the interval and the radicals: the
#: sign and the points left out
_SIGNS: dict[tuple[Expr, Symbol, Optional[Fraction], Optional[Fraction], tuple[tuple[Symbol, Expr], ...]],
             tuple[Optional[int], tuple[Expr, ...]]] = {}


def sign_on_interval(e: Expr, parameter: Symbol, lower: Optional[Fraction], upper: Optional[Fraction],
                     squares: Sequence[tuple[Symbol, Expr]],
                     exceptional: Optional[list[Expr]] = None) -> Optional[int]:
    """The sign of ``e`` on the open interval ``(lower, upper)`` of the
    real ``parameter`` (``None`` for an end at infinity): ``1`` or ``-1``
    when ``e`` is positive or negative on all of it, ``0`` when it is
    zero, :data:`VARIES` when it takes both signs, and ``None`` when this
    function does not tell. ``e`` is a rational function with rational
    coefficients of the parameter and of the symbols of ``squares``,
    ``(A, N)`` for ``A = sqrt(N)`` with ``N`` a function of the parameter
    and of the symbols before it, positive on the interval (``None``
    otherwise).

    The function is an element of the field `\\mathbb{Q}(r)[A_1, \\ldots]`,
    where it vanishes only at a real root of its norm `u^2 - v^2 N` (for
    `u + v A`), is defined off the poles of `u` and `v`, and the radical
    is real off the roots of `N`: between two consecutive real roots of
    these polynomials the sign is constant, the one at a rational point
    in between [1]_. At a root inside the interval (isolated by
    Descartes' rule, refined) the function is evaluated: it must be
    defined and away from zero there for a sign to be claimed. With a
    list ``exceptional`` the sign is claimed off the roots where it is
    not, which are appended to the list (as rational numbers, radicals
    or :class:`~sympy_extras.polys.cad.indexedroot.IndexedRoot`).

    >>> from fractions import Fraction
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals._ellipticfractions import sign_on_interval
    >>> r, A = Symbol('r'), Symbol('A')
    >>> squares = [(A, 3*r**2)]
    >>> sign_on_interval(A - r, r, Fraction(0), None, squares)
    1
    >>> sign_on_interval((1 - r - A)/(1 - r + A), r, Fraction(0), Fraction(1, 3), squares)
    1
    >>> sign_on_interval((1 - r - A)/(1 - r + A), r, Fraction(0), Fraction(1), squares)   # zero at 1/(1 + sqrt(3))
    2
    >>> points = []
    >>> sign_on_interval(1/(r**2 - 2)**2, r, Fraction(0), None, squares, points), points
    (1, [sqrt(2)])

    References
    ==========

    .. [1] S. Basu, R. Pollack, M.-F. Roy, *Algorithms in Real Algebraic
           Geometry*, 2nd ed., Springer, 2006, Section 2.2 (real root
           counting) and Chapter 10 (isolation of the real roots).
    """
    if lower is not None and upper is not None and lower >= upper:
        return None
    key = (e, parameter, lower, upper, tuple(squares))
    if key not in _SIGNS:
        points: list[Expr] = []
        sign = _sign_on_interval(e, parameter, lower, upper, squares, points)
        if len(_SIGNS) > 512:
            _SIGNS.clear()
        _SIGNS[key] = (sign, tuple(points))
    sign, left_out = _SIGNS[key]
    if left_out:
        if exceptional is None:
            return None
        exceptional.extend(left_out)
    return sign


def _sign_on_interval(e: Expr, parameter: Symbol, lower: Optional[Fraction], upper: Optional[Fraction],
                      squares: Sequence[tuple[Symbol, Expr]], exceptional: list[Expr]) -> Optional[int]:
    """:func:`sign_on_interval`, computed: the sign off the points
    appended to ``exceptional``."""
    try:
        found = _critical_of(FunctionConstants(RationalConstants(), parameter), squares, e)
    except _FAILURES:
        return None
    if found is None:
        return None
    zero, polynomials = found
    if zero:
        return 0
    inside = _roots_inside(polynomials, lower, upper)
    if inside is None:
        return None
    # a point of every cell
    marks: list[Optional[Fraction]] = [lower]
    for a, b, _ in inside:
        marks.append(a)
        marks.append(b)
    marks.append(upper)
    signs: set[int] = set()
    for i in range(0, len(marks), 2):
        low, high = marks[i], marks[i + 1]
        if low is None and high is None:
            point = Fraction(0)
        elif low is None and high is not None:
            point = high - 1
        elif high is None and low is not None:
            point = low + 1
        elif low is not None and high is not None:
            if low >= high:
                return None
            point = (low + high) / 2
        else:
            return None
        value = _value_at(e, parameter, point, squares)
        if value is None or abs(value) < _LEAST:
            return None
        signs.add(1 if value > 0 else -1)
    if len(signs) > 1:
        return VARIES
    # at the roots inside: defined and not zero
    exceptional.extend(_undefined_at(e, parameter, squares, inside))
    return signs.pop()


def _undefined_at(e: Expr, parameter: Symbol, squares: Sequence[tuple[Symbol, Expr]],
                  inside: Sequence[tuple[Fraction, Fraction, list[Fraction]]]) -> list[Expr]:
    """The points among the isolated roots ``inside`` at which ``e``
    vanishes or is not defined."""
    found: list[Expr] = []
    # (the reduced form u + v A may have poles of u and v there which
    # cancel: the value next to the root is that of a difference of
    # large numbers, trusted when two working precisions agree on it)
    for a, b, factor_ in inside:
        value = _value_at(e, parameter, (a + b) / 2, squares, 4 * _SIGN_PRECISION)
        again = _value_at(e, parameter, (a + b) / 2, squares, 8 * _SIGN_PRECISION)
        if value is None or again is None or abs(value) < _LEAST or abs(value) > 1 / _LEAST \
                or abs(value - again) > 1e-9 * abs(value):
            found.append(_root_expression(factor_, a, b))
    return found


def zeros_on_interval(e: Expr, parameter: Symbol, lower: Optional[Fraction], upper: Optional[Fraction],
                      squares: Sequence[tuple[Symbol, Expr]]) -> Optional[list[Expr]]:
    """The points of the open interval ``(lower, upper)`` at which ``e``
    (as in :func:`sign_on_interval`, with the same parameters) vanishes
    or is not defined; ``None`` when they are not found, or ``e`` is zero
    everywhere.

    >>> from fractions import Fraction
    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals._ellipticfractions import zeros_on_interval
    >>> r, A = Symbol('r'), Symbol('A')
    >>> zeros_on_interval(A - 2, r, Fraction(0), None, [(A, 3*r**2 + 1)])
    [1]
    >>> zeros_on_interval(A + 2, r, Fraction(0), None, [(A, 3*r**2 + 1)])
    []
    """
    if lower is not None and upper is not None and lower >= upper:
        return None
    try:
        found = _critical_of(FunctionConstants(RationalConstants(), parameter), squares, e)
    except _FAILURES:
        return None
    if found is None or found[0]:
        return None
    inside = _roots_inside(found[1], lower, upper)
    return None if inside is None else _undefined_at(e, parameter, squares, inside)


# ---------------------------------------------------------------------------
# Signs on an interval with algebraic ends, and where they change
# (integration round 32, task EL: the regions of a parameter)

#: an end of an open interval of the parameter: a real algebraic number,
#: ``None`` at infinity
Bound = Optional[Algebraic]


def _integer_polynomial(f: Sequence[Fraction]) -> list[int]:
    """``f`` with integer coefficients, primitive, the leading one
    positive (a minimal polynomial of :class:`Algebraic` when ``f`` is
    irreducible)."""
    denominator = 1
    for c in f:
        denominator = denominator * c.denominator // math.gcd(denominator, c.denominator)
    integers = [int(c * denominator) for c in f]
    content = 0
    for n in integers:
        content = math.gcd(content, n)
    if content == 0:
        return integers
    if integers[0] < 0:
        content = -content
    return [n // content for n in integers]


def _increasing(values: list[Algebraic]) -> list[Algebraic]:
    """The distinct real numbers in increasing order."""
    result: list[Algebraic] = []
    for value in values:
        position = 0
        duplicate = False
        for other in result:
            if value == other:
                duplicate = True
                break
            if value > other:
                position += 1
        if not duplicate:
            result.insert(position, value)
    return result


def real_roots_between(polynomials: Sequence[list[Fraction]], lower: Bound, upper: Bound) -> list[Algebraic]:
    """The distinct real roots of the ``polynomials`` (rational
    coefficients, highest degree first) in the open interval ``(lower,
    upper)``, in increasing order, as exact real algebraic numbers (an
    irreducible factor and an isolating interval each).

    >>> from fractions import Fraction
    >>> from sympy_extras.polys.numberfields.qqbar import Algebraic
    >>> from sympy_extras.integrals._ellipticfractions import real_roots_between
    >>> two = Algebraic.from_rational(2)
    >>> real_roots_between([[Fraction(1), Fraction(0), Fraction(-8)], [Fraction(1), Fraction(-2)]], None, two.nth_root(2) * 2)
    [Algebraic([1, 0, -8], -2.828427125), Algebraic([1, -2], 2)]
    """
    found: list[Algebraic] = []
    seen: set[tuple[int, ...]] = set()
    for polynomial in polynomials:
        if dup_degree(polynomial) < 1:
            continue
        for factor_, _multiplicity in dup_qq_factor(polynomial, QQ)[1]:
            integers = _integer_polynomial(factor_)
            if tuple(integers) in seen:
                continue
            seen.add(tuple(integers))
            roots: list[Algebraic] = []
            if len(integers) == 2:
                roots.append(Algebraic.from_rational(Fraction(-integers[1], integers[0])))
            else:
                for interval in dup_isolate_real_roots_sqf([Fraction(c) for c in integers]):
                    roots.append(Algebraic(integers, interval, None))
            for root in roots:
                if (lower is None or lower < root) and (upper is None or root < upper):
                    found.append(root)
    return _increasing(found)


def _simplest_between(p: Fraction, q: Fraction) -> Fraction:
    """The rational number with the least denominator in the open
    interval ``(p, q)``, ``p < q``, the one of least modulus among them
    (by continued fractions)."""
    if p < 0 < q:
        return Fraction(0)
    if q <= 0:
        return -_simplest_between(-q, -p)
    n = math.floor(p)
    if n + 1 < q:
        return Fraction(n + 1)
    if p == n:
        return n + Fraction(1, math.floor(1 / (q - n)) + 1)
    return n + 1 / _simplest_between(1 / (q - n), 1 / (p - n))


def rational_between(lower: Bound, upper: Bound) -> Fraction:
    """A simple rational number inside the open interval ``(lower,
    upper)`` (not empty), away from its ends: in the middle third of a
    bounded interval, at a distance of one at least from the end of an
    unbounded one, ``0`` when it can be.

    >>> from sympy_extras.polys.numberfields.qqbar import Algebraic
    >>> from sympy_extras.integrals._ellipticfractions import rational_between
    >>> two = Algebraic.from_rational(2)
    >>> rational_between(None, None), rational_between(-two, two), rational_between(two.nth_root(2), two)
    (Fraction(0, 1), Fraction(0, 1), Fraction(7, 4))
    >>> rational_between(two, None), rational_between(None, -two)
    (Fraction(3, 1), Fraction(-3, 1))
    """
    if lower is None and upper is None:
        return Fraction(0)
    if lower is None:
        assert upper is not None
        low, _ = upper.real_interval()
        return Fraction(min(0, math.floor(low) - 1))
    if upper is None:
        _, high = lower.real_interval()
        return Fraction(max(0, math.floor(high) + 1))
    while True:
        _, below = lower.real_interval()
        above, _ = upper.real_interval()
        if below < above:
            third = (above - below) / 3
            return _simplest_between(below + third, above - third)
        lower.refine_real()
        upper.refine_real()


def _defined_at(e: Expr, parameter: Symbol, root: Algebraic, squares: Sequence[tuple[Symbol, Expr]]) -> bool:
    """Whether ``e`` is defined and not zero at the real algebraic
    ``root`` of the parameter: evaluated there (a rational root) or next
    to it, at two working precisions which must agree (as
    :func:`_undefined_at`)."""
    low, high, _, _ = root.enclosure(_ROOT_WIDTH)
    point = (low + high) / 2
    value = _value_at(e, parameter, point, squares, 4 * _SIGN_PRECISION)
    again = _value_at(e, parameter, point, squares, 8 * _SIGN_PRECISION)
    return not (value is None or again is None or abs(value) < _LEAST or abs(value) > 1 / _LEAST
                or abs(value - again) > 1e-9 * abs(value))


#: the answers of :func:`region_sign`, by the function, the interval and
#: the radicals
_REGION_SIGNS: dict[tuple[Expr, Symbol, Bound, Bound, tuple[tuple[Symbol, Expr], ...]],
                    tuple[Optional[int], tuple[Algebraic, ...]]] = {}


def region_sign(e: Expr, parameter: Symbol, lower: Bound, upper: Bound,
                squares: Sequence[tuple[Symbol, Expr]]) -> tuple[Optional[int], list[Algebraic]]:
    """The sign of ``e`` on the open interval ``(lower, upper)`` of the
    real ``parameter``, whose ends are real algebraic numbers, and the
    points of the interval where it changes: ``(sign, points)`` with the
    sign ``1``, ``-1`` or ``0`` (zero everywhere) off the points, or
    :data:`VARIES`, and the points (exact real algebraic numbers, in
    increasing order) at which ``e`` vanishes, is not defined, or takes
    different signs on the two sides; ``(None, [])`` when this function
    does not tell. ``e`` and ``squares`` are as for
    :func:`sign_on_interval`, whose method this is: the sign is constant
    between consecutive real roots of the critical polynomials of ``e``
    and is read at a rational point there; at a root it is evaluated
    (next to it, at two precisions, for an irrational one).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.numberfields.qqbar import Algebraic
    >>> from sympy_extras.integrals._ellipticfractions import region_sign
    >>> a = Symbol('a')
    >>> region_sign(a**2 - 4, a, None, None, [])
    (2, [Algebraic([1, 2], -2), Algebraic([1, -2], 2)])
    >>> region_sign(a**2 - 4, a, Algebraic.from_rational(2), None, [])
    (1, [])
    >>> region_sign((a - 1)**2, a, None, None, [])
    (1, [Algebraic([1, -1], 1)])
    """
    key = (e, parameter, lower, upper, tuple(squares))
    if key not in _REGION_SIGNS:
        found = _region_sign(e, parameter, lower, upper, squares)
        if len(_REGION_SIGNS) > 512:
            _REGION_SIGNS.clear()
        _REGION_SIGNS[key] = (found[0], tuple(found[1]))
    sign, points = _REGION_SIGNS[key]
    return sign, list(points)


def _region_sign(e: Expr, parameter: Symbol, lower: Bound, upper: Bound,
                 squares: Sequence[tuple[Symbol, Expr]]) -> tuple[Optional[int], list[Algebraic]]:
    """:func:`region_sign`, computed."""
    if lower is not None and upper is not None and not lower < upper:
        return None, []
    try:
        found = _critical_of(FunctionConstants(RationalConstants(), parameter), squares, e)
    except _FAILURES:
        return None, []
    if found is None:
        return None, []
    zero, polynomials = found
    if zero:
        return 0, []
    try:
        roots = real_roots_between(polynomials, lower, upper)
    except _FAILURES:
        return None, []
    marks: list[Bound] = [lower]
    marks.extend(roots)
    marks.append(upper)
    signs: list[int] = []
    for low, high in zip(marks[:-1], marks[1:]):
        value = _value_at(e, parameter, rational_between(low, high), squares)
        if value is None or abs(value) < _LEAST:
            return None, []
        signs.append(1 if value > 0 else -1)
    points = [root for i, root in enumerate(roots)
              if signs[i] != signs[i + 1] or not _defined_at(e, parameter, root, squares)]
    return (signs[0] if all(sign == signs[0] for sign in signs) else VARIES), points


# ---------------------------------------------------------------------------
# The choice of the field

def _constants_of(e: Expr, variables: Sequence[Symbol], found: dict[Expr, bool]) -> None:
    """The constants of ``e`` which are not rational numbers, symbols,
    sums, products or integer powers (the keys of ``found``, in the order
    met)."""
    if isinstance(e, (Rational, Symbol)):
        return
    if isinstance(e, (Add, Mul)):
        for a in e.args:
            if isinstance(a, Expr):
                _constants_of(a, variables, found)
        return
    if isinstance(e, Pow) and isinstance(e.exp, Integer):
        _constants_of(e.base, variables, found)
        return
    if any(v in e.free_symbols for v in variables):
        return
    if isinstance(e, Pow) and isinstance(e.exp, Rational) and e.exp.p != 1 and not e.base.free_symbols:
        _constants_of(pow(e.base, Rational(1, e.exp.q)), variables, found)
        return
    found[e] = True


def constant_signature(exprs: Sequence[Expr], variables: Sequence[Symbol],
                       squares: Optional[dict[Symbol, Expr]] = None) -> tuple[frozenset[Symbol], tuple[Expr, ...]]:
    """What :func:`constant_field` reads in its arguments to choose the
    field: the symbols of the expressions and of the squares, and the
    other constants in the order met. Expressions with the same
    signature (and the same squares) have the same field.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.integrals._ellipticfractions import constant_signature
    >>> s, r = Symbol('s'), Symbol('r')
    >>> constant_signature([r/(s - sqrt(2))], [s]) == constant_signature([r/(s - sqrt(2)), r + 1], [s])
    True
    """
    scanned: list[Expr] = list(exprs) + list(({} if squares is None else squares).values())
    found: dict[Expr, bool] = {}
    symbols: set[Symbol] = set()
    for e in scanned:
        _constants_of(e, variables, found)
        symbols |= {symbol for symbol in e.free_symbols if isinstance(symbol, Symbol)}
    return (frozenset(symbols), tuple(found))


def _with_radicals(base: Constants[T], radicals: Sequence[tuple[Symbol, Expr]], s: Symbol) -> Optional[Fractions]:
    """The field ``base`` with the square roots ``radicals`` adjoined in
    turn (``None`` when a square is not an element of the field below
    it)."""
    if not radicals:
        return _TypedFractions(base, s)
    symbol, square = radicals[0]
    element = base.element(square)
    if element is None:
        return None
    return _with_radicals(RadicalConstants(base, symbol, element), radicals[1:], s)


def constant_field(exprs: Sequence[Expr], variables: Sequence[Symbol],
                   squares: Optional[dict[Symbol, Expr]] = None,
                   algebraic: Optional[tuple[Symbol, list[Fraction]]] = None, reduced: bool = False) -> Fractions:
    """The field of the constants of the expressions ``exprs`` (rational
    functions of the ``variables``, the last of which is the variable
    ``s`` of the partial fractions): the rational numbers, a number
    field for the radicals of rational numbers and ``I``, the rational
    functions of one parameter over these, the rational functions of
    several symbols (the constants independent symbols) otherwise; on
    top of it the square roots of ``squares``, ``{A: N}`` for symbols
    ``A`` of the expressions standing for ``sqrt(N)`` with ``N`` in the
    field. ``algebraic`` is a symbol standing for a root of a monic
    irreducible polynomial with rational coefficients (dense, highest
    degree first): when it is the only symbol and there is no other
    constant, the field is the number field of that root. Over several
    parameters the radicals are independent symbols unless ``reduced``
    (then the field is ``K(A_1)...(A_k)`` with ``A_i**2 = N_i`` over the
    rational functions of the parameters, in which an element which is
    zero is seen to be: the maps of
    :mod:`~sympy_extras.integrals.elliptic_indefinite` compare constants
    read at two points).

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.integrals._ellipticfractions import constant_field
    >>> s, r, A = Symbol('s'), Symbol('r'), Symbol('A')
    >>> field = constant_field([A/(s - A)], [s], {A: 3*r**2 + 1})
    >>> field.normal(1/(A - 1)), field.normal(A**3)
    (A/(3*r**2) + 1/(3*r**2), A*(3*r**2 + 1))
    """
    s = variables[-1]
    roots = {} if squares is None else squares
    scanned: list[Expr] = list(exprs) + list(roots.values())
    found: dict[Expr, bool] = {}
    symbols: set[Symbol] = set()
    for e in scanned:
        _constants_of(e, variables, found)
        symbols |= {symbol for symbol in e.free_symbols if isinstance(symbol, Symbol)}
    adjoined = [(symbol, square) for symbol, square in roots.items() if symbol in symbols]
    hidden = {symbol for symbol, _ in adjoined} | set(variables)
    parameters = sorted((symbol for symbol in symbols if symbol not in hidden), key=lambda symbol: symbol.name)
    if len(parameters) > 1 and not reduced:
        # over several symbols the reduced forms modulo A**2 = N are the
        # larger ones (every inverse is rationalised): the radicals stay
        # symbols, as the parameters are
        parameters = sorted(parameters + [symbol for symbol, _ in adjoined], key=lambda symbol: symbol.name)
        adjoined = []
    atoms = list(found)
    result: Optional[Fractions] = None
    number_field = _number_field(atoms) if atoms and not any(atom.free_symbols for atom in atoms) else None
    if algebraic is not None and not atoms and parameters == [algebraic[0]]:
        result = _with_radicals(RootConstants(algebraic[0], algebraic[1]), adjoined, s)
    elif not atoms and not parameters:
        result = _with_radicals(RationalConstants(), adjoined, s)
    elif number_field is not None and not parameters:
        result = _with_radicals(AlgebraicConstants(number_field), adjoined, s)
    elif number_field is not None and len(parameters) == 1:
        result = _with_radicals(FunctionConstants(AlgebraicConstants(number_field), parameters[0]), adjoined, s)
    else:
        generators: list[Expr] = list(parameters)
        generators.extend(atoms)
        result = _with_radicals(SymbolConstants(generators), adjoined, s)
    if result is None:
        # a square which is not an element of the field: the radicals are symbols too
        every: list[Expr] = list(parameters)
        every.extend(symbol for symbol, _ in adjoined)
        every.extend(atoms)
        result = _TypedFractions(SymbolConstants(every), s)
    return result
