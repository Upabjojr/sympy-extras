r"""Trager's algorithm on a general curve with symbolic parameters: the
field of constants is `C = \mathbb{Q}(a, b, \ldots)`.

The integrand is rational in `x`, in radicals of rational functions of
`x` (nested or not, of any index, as for
:mod:`sympy_extras.integrals.curves`) and in parameters `a, b, \ldots`
which are not `x`; it is written in the function field `C(x)[y]/(F)` of
a primitive element `y = \sum_i k_i g_i` of its radicals, `C` the field
of rational functions of the parameters
(:class:`~sympy_extras.polys.domains.sparsefractionfield.SparseFractionField`).
The steps of :mod:`sympy_extras.integrals.curves` which hold over any
field of constants of characteristic zero are run over `C` [Trager]_,
[Bronstein]_:

0. **The curve.** The minimal polynomial `F` of `y` over `C(x)` is read
   off the powers of `y` in the monomial basis of the radicals; it is
   irreducible (the radicals are independent) when a specialisation of
   the parameters and of `x` to integers keeping its degree is
   irreducible over the rationals (a factorisation over `C(x)` would
   specialise to one, Gauss's lemma keeping the degrees), else by the
   multivariate factorisation.
1. **The change of variable** `x = N + 1/z` with an integer `N` which is
   neither a pole of the integrand nor a root of the discriminant (as
   rational functions of the parameters), and **the Hermite reduction**
   in an integral basis of the curve over `C[z]` normal at infinity
   (:class:`~sympy_extras.polys.functionfields.FunctionField` over `C`,
   :func:`sympy_extras.integrals.curves._hermite_steps`): `f = g' + h`,
   `h = \sum_i A_i w_i/D` with `D` squarefree.
2. **Trager's criterion at infinity**: when `h z^2` is not integral at
   infinity the integral is **not elementary**.
3. **A differential of the first kind.** The residues of `h\,dz` at the
   places above the roots of `D` all vanish exactly when `A = \sum_i A_i
   w_i` vanishes at all of them, that is when `A` lies in the radical of
   `D \mathcal{O}` (a place above a simple root of `D` with ramification
   `e` has `\operatorname{ord}(h\,dz) = \operatorname{ord}(A) - 1`), that
   is when `A^n \in D \mathcal{O}` (the ramification is at most `n`):
   the coordinates of `A^n` in the integral basis are divisible by `D`.
   Then `h\,dz` is a nonzero differential of the first kind and the
   integral is **not elementary**.

What is not done with parameters: the logarithmic part. The residues
are then algebraic over `C`, at places above the roots of `D` defined
over algebraic extensions of `C` (the Puiseux expansions and the number
fields of :mod:`sympy_extras.polys.puiseux` are over the rationals), so
the integral is left **undecided** and the remainder `h` returned: an
elementary part found by the Hermite reduction with the rest to
integrate.

**Generic parameters.** The computation divides by rational functions
of the parameters: the elementary part is an antiderivative for the
values of the parameters at which it is defined, and a verdict *not
elementary* holds for generic values, that is for all but the values
where a polynomial in the parameters vanishes (the curve may degenerate
there: `(x^3 + a)^{1/3}/x` is `1` at `a = 0`). This is the convention of
:mod:`sympy_extras.integrals.trager` for the square roots, and of the
Risch algorithm (``docs/conventions.md``).

The module works on the objects of the core and imports no SymPy.

Examples
========

>>> from sympy_extras.core import symbols, Rational
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.curves_parametric import (parametric_curve_antiderivative,
...     is_nonelementary_on_parametric_curve)
>>> x, a = symbols('x a')
>>> F = parametric_curve_antiderivative(1/(sqrt(x + a) + sqrt(x - a)), x)
>>> F
(a*sqrt(-a + x) + a*sqrt(a + x) - x*sqrt(-a + x) + x*sqrt(a + x))/(3*a)
>>> is_nonelementary_on_parametric_curve((x**2 - a)**Rational(1, 3), x)
True

References
==========

.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984 (the Hermite reduction in an integral basis, the
   criterion at infinity, chapter 2).
.. [Bronstein] M. Bronstein, *Symbolic integration tutorial*, ISSAC 1998,
   section 2.
"""
from __future__ import annotations

import random
from fractions import Fraction
from typing import Final, Optional

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys import densebasic, densetools
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
from sympy_extras.polys.euclidtools import dup_discriminant
from sympy_extras.polys.functionfields import Element, FunctionField, _inverse
from sympy_extras.polys.polytools import cancel, degree as poly_degree, factor_list
from sympy_extras.polys.polyutils import dict_from_expr
from sympy_extras.simplify.radsimp import fraction

from .curves import (_combination, _degree, _generators, _Generator, _hermite_steps, _substituted,
                     _unit_monomial)

__all__ = ['ParametricIntegrand', 'ParametricCurveIntegral', 'integrate_on_parametric_curve',
           'parametric_curve_reduce', 'parametric_curve_antiderivative', 'is_nonelementary_on_parametric_curve']

#: an element of the field of the parameters
Constant = SparseFracElement[Fraction]

#: a polynomial over the field of the parameters, highest degree first
CPoly = list[Constant]

#: an element of `C(x)`
CFraction = FracElement[Constant]

#: the exponents of a monomial in the radicals
Monomial = tuple[int, ...]

#: an element of the algebra of the radicals by its monomials
AlgebraElement = dict[Monomial, CFraction]


class _Algebra:
    """The algebra `C(x)[g_1, \\ldots, g_m]/(g_i^{q_i} - \\text{base}_i)`
    with the monomial basis `\\prod g_i^{e_i}`, `e_i < q_i` (as
    :class:`sympy_extras.integrals.curves._Algebra` over the parameters)."""

    def __init__(self, generators: list[_Generator], Kx: FractionField[Constant]) -> None:
        self.generators: Final[list[_Generator]] = generators
        self.Kx: Final[FractionField[Constant]] = Kx
        self.names: Final[list[str]] = [g.symbol.name for g in generators]
        dimension = 1
        for g in generators:
            dimension *= g.q
        self.dimension: Final[int] = dimension
        bases: list[AlgebraElement] = []
        self.bases: Final[list[AlgebraElement]] = bases
        for g in generators:
            bases.append(self.from_expr(g.base))
        monomials: list[Monomial] = []
        self._enumerate((), 0, monomials)
        self.monomials: Final[list[Monomial]] = monomials
        self.index: Final[dict[Monomial, int]] = {m: i for i, m in enumerate(monomials)}

    def _enumerate(self, prefix: Monomial, k: int, monomials: list[Monomial]) -> None:
        if k == len(self.generators):
            monomials.append(prefix)
            return
        for e in range(self.generators[k].q):
            self._enumerate(prefix + (e,), k + 1, monomials)

    def from_expr(self, expr: Expr) -> AlgebraElement:
        result: AlgebraElement = {}
        for monomial, coefficient in dict_from_expr(expr, self.names, self.Kx).items():
            result = self.add(result, self.reduce({monomial: coefficient}))
        return result

    def add(self, a: AlgebraElement, b: AlgebraElement) -> AlgebraElement:
        Kx = self.Kx
        result = dict(a)
        for monomial, c in b.items():
            total = Kx.add(result.get(monomial, Kx.zero), c)
            if not total.numer:
                result.pop(monomial, None)
            else:
                result[monomial] = total
        return result

    def reduce(self, a: AlgebraElement) -> AlgebraElement:
        Kx = self.Kx
        result: AlgebraElement = {}
        pending = dict(a)
        while pending:
            monomial, c = pending.popitem()
            high = max((i for i, e in enumerate(monomial) if e >= self.generators[i].q), default=-1)
            if high < 0:
                result = self.add(result, {monomial: c})
                continue
            lowered = list(monomial)
            lowered[high] -= self.generators[high].q
            for base_monomial, d in self.bases[high].items():
                product = tuple(u + v for u, v in zip(lowered, base_monomial))
                pending = self.add(pending, {product: Kx.mul(c, d)})
        return result

    def multiply(self, a: AlgebraElement, b: AlgebraElement) -> AlgebraElement:
        Kx = self.Kx
        product: AlgebraElement = {}
        for m1, c in a.items():
            for m2, d in b.items():
                product = self.add(product, {tuple(u + v for u, v in zip(m1, m2)): Kx.mul(c, d)})
        return self.reduce(product)

    def vector(self, a: AlgebraElement) -> list[CFraction]:
        row = [self.Kx.zero] * self.dimension
        for monomial, c in a.items():
            row[self.index[monomial]] = c
        return row


class ParametricIntegrand:
    """An integrand rational in `x`, in radicals and in parameters, as an
    element of the function field over `C = \\mathbb{Q}(\\text{parameters})`
    of a primitive element of its radicals; ``ValueError`` when it is not
    one (no parameter, no radical, a radical of the parameters alone, a
    function which is not algebraic, dependent radicals).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import sqrt
    >>> from sympy_extras.integrals.curves_parametric import ParametricIntegrand
    >>> x, a, y = symbols('x a y')
    >>> A = ParametricIntegrand(1/(sqrt(x + a) + sqrt(x - a)), x)
    >>> A.parameters, A.curve.xreplace({A.y: y})
    ([a], 4*a**2 - 4*x*y**2 + y**4)
    """

    def __init__(self, f: ExprLike, x: Symbol) -> None:
        f_ = to_expr(f)
        parameters = sorted((s for s in f_.free_symbols if s != x), key=lambda s: s.name)
        if not parameters:
            raise ValueError(f"{f_} has no parameter")
        names = [p.name for p in parameters]
        if len(set(names)) != len(names) or x.name in names:
            raise ValueError("parameters with the same name")
        self.x: Final[Symbol] = x
        self.original: Final[Expr] = f_
        self.parameters: Final[list[Symbol]] = parameters
        C: SparseFractionField[Fraction] = SparseFractionField(RationalPolynomialRing(names))
        self.C: Final[SparseFractionField[Fraction]] = C
        #: the parameters as the typed polynomials write them back (by
        #: name) and as they are
        self.restore: Final[dict[Basic, Basic]] = {Symbol(p.name): p for p in parameters if Symbol(p.name) != p}
        generators, rewritten = _generators(f_, x)
        if not generators:
            raise ValueError(f"{f_} is rational in {x}")
        if any(x not in g.base.free_symbols for g in generators):
            raise ValueError(f"{f_} has a radical of the parameters alone")
        if rewritten.is_rational_function(x, *[g.symbol for g in generators], *parameters) is not True:
            raise ValueError(f"{f_} is not an algebraic function of {x} over the parameters")
        self.generators: Final[list[_Generator]] = generators
        R: PolynomialRing[Constant] = PolynomialRing(C, x.name)
        Kx: FractionField[Constant] = FractionField(R)
        self.R: Final[PolynomialRing[Constant]] = R
        algebra = _Algebra(generators, Kx)
        self.algebra: Final[_Algebra] = algebra
        y = Dummy('y')
        self.y: Final[Dummy] = y
        m = len(generators)
        rng = random.Random(str(f_))
        weights: list[int] = [1] * m
        found: Optional[tuple[list[list[CFraction]], list[list[CFraction]], list[CPoly]]] = None
        for _ in range(6):
            theta_element = algebra.reduce({_unit_monomial(m, i): Kx.from_int(k) for i, k in enumerate(weights)})
            found = self._minimal_polynomial(theta_element)
            if found is not None:
                break
            weights = [rng.randint(1, 7) for _ in generators]
        if found is None:
            raise ValueError(f"the radicals of {f_} are dependent")
        powers, inverse, curve = found
        self.weights: Final[list[int]] = weights
        self.curve_coefficients: Final[list[CPoly]] = curve
        self.curve: Final[Expr] = self._curve_expr(curve, y)
        field: FunctionField[Constant] = FunctionField(curve, x, y, C)
        self.field: Final[FunctionField[Constant]] = field
        self.power_matrix: Final[list[list[CFraction]]] = powers
        self.power_matrix_inverse: Final[list[list[CFraction]]] = inverse
        try:
            numerator, denominator = fraction(cancel(rewritten))
            element = self._polynomial_to_field(numerator) * self._polynomial_to_field(denominator).inverse()
        except ZeroDivisionError:
            raise ValueError(f"{f_} has a denominator which vanishes on the curve") from None
        self.element: Final[Element[Constant]] = element

    def constant_expr(self, c: Constant) -> Expr:
        """An element of `C` as an expression in the parameters."""
        e = self.C.to_expr(c)
        if not self.restore:
            return e
        restored = e._xreplace_evaluated(self.restore)
        if not isinstance(restored, Expr):
            raise TypeError(f"{restored} is not an expression")
        return restored

    def poly_expr(self, p: CPoly, x: Expr) -> Expr:
        """A polynomial over `C` as an expression in ``x``."""
        n = len(p) - 1
        parts: list[Expr] = []
        for i, c in enumerate(p):
            if not self.C.is_zero(c):
                k = n - i
                value = self.constant_expr(c)
                parts.append(value if k == 0 else mul(value, x if k == 1 else pow(x, Integer(k))))
        return add(*parts) if parts else Integer(0)

    def _curve_expr(self, curve: list[CPoly], y: Symbol) -> Expr:
        n = len(curve) - 1
        return add(*[mul(self.poly_expr(c, self.x), pow(y, Integer(n - i))) for i, c in enumerate(curve) if c])

    def _minimal_polynomial(self, theta: AlgebraElement
                            ) -> Optional[tuple[list[list[CFraction]], list[list[CFraction]], list[CPoly]]]:
        """The powers of ``theta`` in the monomial basis, the inverse of
        their matrix and the minimal polynomial of ``theta`` over `C(x)`
        with polynomial coefficients, when it has the degree of the algebra
        and is irreducible (``None`` otherwise)."""
        algebra = self.algebra
        Kx = algebra.Kx
        R = self.R
        n = algebra.dimension
        m = len(algebra.generators)
        power: AlgebraElement = {(0,) * m: Kx.one}
        rows: list[list[CFraction]] = []
        for _ in range(n):
            rows.append(algebra.vector(power))
            power = algebra.multiply(power, theta)
        try:
            inverse = _inverse(rows, Kx)
        except ZeroDivisionError:
            return None
        last = algebra.vector(power)
        a = [Kx.zero] * n
        for i in range(n):
            for j in range(n):
                if last[i].numer and inverse[i][j].numer:
                    a[j] = Kx.add(a[j], Kx.mul(last[i], inverse[i][j]))
        monic = [Kx.one] + [Kx.neg(a[n - 1 - k]) for k in range(n)]
        denominator = R.one
        for c in monic:
            if c.numer:
                denominator = R.lcm(denominator, c.denom)
        curve = [R.exquo(R.mul(c.numer, denominator), c.denom) if c.numer else R.zero for c in monic]
        if not self._is_irreducible(curve):
            return None
        return rows, inverse, curve

    def _is_irreducible(self, curve: list[CPoly]) -> bool:
        """Whether the curve is irreducible over `C(x)`: irreducible over
        the rationals at a specialisation of the parameters and of `x` to
        integers which keeps its degree, else by the multivariate
        factorisation."""
        n = len(curve) - 1
        y = Dummy('y')
        expression = self._curve_expr(curve, y)
        numerator = fraction(cancel(expression))[0]
        rng = random.Random(n)
        variables = [self.x] + self.parameters
        for _ in range(8):
            values: dict[Basic, Basic] = {v: Integer(rng.randint(-9, 9)) for v in variables}
            specialised = numerator._xreplace_evaluated(values)
            if not isinstance(specialised, Expr) or specialised.free_symbols - {y}:
                continue
            if poly_degree(specialised, y) != n:
                continue
            _, factors = factor_list(specialised, y)
            in_y = [(g, k) for g, k in factors if y in g.free_symbols]
            if len(in_y) == 1 and in_y[0][1] == Integer(1) and poly_degree(in_y[0][0], y) == n:
                return True
        _, factors = factor_list(numerator, y, *variables)
        in_y = [(g, k) for g, k in factors if y in g.free_symbols]
        return len(in_y) == 1 and in_y[0][1] == Integer(1) and poly_degree(in_y[0][0], y) == n

    def _polynomial_to_field(self, p: Expr) -> Element[Constant]:
        algebra = self.algebra
        Kx = algebra.Kx
        vector = algebra.vector(algebra.from_expr(p))
        n = algebra.dimension
        coordinates = [Kx.zero] * n
        for i, c in enumerate(vector):
            if not c.numer:
                continue
            row = self.power_matrix_inverse[i]
            for j in range(n):
                if row[j].numer:
                    coordinates[j] = Kx.add(coordinates[j], Kx.mul(c, row[j]))
        E = self.field
        unit = Kx.from_ring(E.unit)
        result: list[CFraction] = []
        scale = Kx.one
        for c in coordinates:
            result.append(Kx.quo(c, scale))
            scale = Kx.mul(scale, unit)
        return Element(E, result)

    def radicals_expr(self, coordinates: list[CFraction]) -> Expr:
        """The element with these coordinates (elements of `C(x)`) in the
        powers of the primitive element `y` written in the original
        radicals, cancelled."""
        R = self.R
        Kx = self.algebra.Kx
        totals: list[CFraction] = []
        for j in range(len(self.algebra.monomials)):
            total = Kx.zero
            for i, c in enumerate(coordinates):
                v = self.power_matrix[i][j]
                if c.numer and v.numer:
                    total = Kx.add(total, Kx.mul(c, v))
            totals.append(total)
        denominator = R.one
        for c in totals:
            if c.numer:
                denominator = R.lcm(denominator, c.denom)
        radicals = [g.original for g in self.generators]
        terms: list[Expr] = []
        for monomial, c in zip(self.algebra.monomials, totals):
            if not c.numer:
                continue
            numerator = R.exquo(R.mul(c.numer, denominator), c.denom)
            term = mul(*[pow(s, Integer(e)) for s, e in zip(radicals, monomial)])
            terms.append(mul(self.poly_expr(numerator, self.x), term))
        if not terms:
            return Integer(0)
        return cancel(mul(add(*terms), pow(self.poly_expr(denominator, self.x), Integer(-1))))


def _substituted_fraction(c: CFraction, A: CPoly, B: CPoly, target: FractionField[Constant]) -> CFraction:
    """`c(A/B)` for `c` in `C(t)`, an element of ``target``."""
    if not c.numer:
        return target.zero
    K = target.ground
    da = densebasic.dup_degree(c.numer)
    db = densebasic.dup_degree(c.denom)
    numerator = _substituted(c.numer, A, B, da, K)
    denominator = _substituted(c.denom, A, B, db, K)
    R = target.ring
    if db >= da:
        numerator = R.mul(numerator, R.pow(B, db - da))
    else:
        denominator = R.mul(denominator, R.pow(B, da - db))
    return target.new(numerator, denominator)


class _Transformed:
    """The integrand and the curve after `x = N + 1/z`, over `C`."""

    def __init__(self, integrand: ParametricIntegrand, N: int) -> None:
        self.integrand: Final[ParametricIntegrand] = integrand
        self.N: Final[int] = N
        C = integrand.C
        z = Dummy('z')
        self.z: Final[Dummy] = z
        curve_x = integrand.curve_coefficients
        d = max(densebasic.dup_degree(c) for c in curve_x if c)
        self.forward_A: Final[CPoly] = densebasic.dup_strip([C.from_int(N), C.one], C)
        self.forward_B: Final[CPoly] = [C.one, C.zero]
        curve = [_substituted(c, self.forward_A, self.forward_B, d, C) for c in curve_x]
        field: FunctionField[Constant] = FunctionField(curve, z, integrand.y, C)
        self.field: Final[FunctionField[Constant]] = field
        Kz = field.Kx
        unit_x = _substituted_fraction(integrand.field.Kx.from_ring(integrand.field.unit), self.forward_A,
                                       self.forward_B, Kz)
        self.unit_ratio: Final[CFraction] = Kz.quo(unit_x, Kz.from_ring(field.unit))
        minus_z2 = Kz.new([C.from_int(-1)], [C.one, C.zero, C.zero])
        self.integrand_element: Final[Element[Constant]] = self.to_z(integrand.element).scaled(minus_z2)

    def to_z(self, e: Element[Constant]) -> Element[Constant]:
        """An element of the field in `x` as an element of the field in `z`."""
        Kz = self.field.Kx
        coefficients: list[CFraction] = []
        ratio = Kz.one
        for c in e.coefficients:
            coefficients.append(Kz.mul(_substituted_fraction(c, self.forward_A, self.forward_B, Kz), ratio))
            ratio = Kz.mul(ratio, self.unit_ratio)
        return Element(self.field, coefficients)

    def to_x_expr(self, e: Element[Constant]) -> Expr:
        """An element of the field in `z` as an expression in `x`, the
        original radicals and the parameters."""
        integrand = self.integrand
        C = integrand.C
        Kz = e.field.Kx
        Kx = integrand.algebra.Kx
        unit = Kz.from_ring(self.field.unit)
        A: CPoly = [C.one]
        B: CPoly = densebasic.dup_strip([C.one, C.from_int(-self.N)], C)
        coordinates: list[CFraction] = []
        scale = Kz.one
        for c in e.coefficients:
            coordinates.append(_substituted_fraction(Kz.mul(c, scale), A, B, Kx))
            scale = Kz.mul(scale, unit)
        return integrand.radicals_expr(coordinates)


def _regular_integer(integrand: ParametricIntegrand) -> int:
    """An integer which is neither a pole of the integrand nor a root of
    the discriminant of the curve, as rational functions of the
    parameters."""
    C = integrand.C
    R = integrand.R
    polynomials: list[CPoly] = [dup_discriminant(integrand.curve_coefficients, R)]
    for c in integrand.element.coefficients:
        polynomials.append(c.denom)
    polynomials.append(integrand.field.unit)
    expressions = [fraction(cancel(g.base))[1] for g in integrand.generators]
    x = integrand.x
    for N in [0, 1, -1, 2, -2, 3, -3, 5, -5, 7, -7, 11, 13, 17, 19, 23]:
        point = C.from_int(N)
        if any(C.is_zero(densetools.dup_eval(p, point, C)) for p in polynomials):
            continue
        if all(d._xreplace_evaluated({x: Integer(N)}) != Integer(0) for d in expressions):
            return N
    raise ValueError("no regular integer found")


class ParametricCurveIntegral:
    """The pieces of the integral of an algebraic integrand with
    parameters: the elementary part `g` of the Hermite reduction, the
    verdict ``nonelementary`` (``True`` when the integral is proved not
    elementary for generic parameters, ``False`` when ``g`` is an
    antiderivative, ``None`` when undecided) with its reason, and the
    integrand left (in `z`, ``None`` when nothing is left)."""

    def __init__(self, transformed: _Transformed, g: Element[Constant], nonelementary: Optional[bool],
                 reason: str, remainder: Optional[Element[Constant]]) -> None:
        self.transformed: Final[_Transformed] = transformed
        self.integrand: Final[ParametricIntegrand] = transformed.integrand
        self.g: Final[Element[Constant]] = g
        self.nonelementary: Final[Optional[bool]] = nonelementary
        #: ``'elementary'``, ``'pole at infinity'``, ``'first kind'`` or
        #: ``'residues'`` (the logarithmic part with parameters, not done)
        self.reason: Final[str] = reason
        self.remainder: Final[Optional[Element[Constant]]] = remainder

    def elementary_part(self) -> Expr:
        """The elementary part found, in `x`, the original radicals and the
        parameters."""
        return self.transformed.to_x_expr(self.g)

    def remainder_expr(self) -> Expr:
        """The remaining integrand in `x`."""
        if self.remainder is None:
            return Integer(0)
        T = self.transformed
        x = self.integrand.x
        # the remainder is a function of z integrated in dz = -dx/(x - N)^2
        return cancel(mul(Integer(-1), T.to_x_expr(self.remainder), pow(add(x, Integer(-T.N)), Integer(-2))))


def integrate_on_parametric_curve(f: ExprLike, x: Symbol) -> ParametricCurveIntegral:
    """The Hermite reduction of an algebraic integrand with parameters on
    the curve of its radicals over `\\mathbb{Q}(\\text{parameters})`, and
    the two criteria which prove its integral not elementary for generic
    parameters (a pole at infinity, a differential of the first kind);
    ``ValueError`` when ``f`` is not such an integrand.

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.integrals.curves_parametric import integrate_on_parametric_curve
    >>> x, a = symbols('x a')
    >>> result = integrate_on_parametric_curve(x/(x**4 + a)**Rational(1, 4), x)
    >>> result.nonelementary, result.reason
    (True, 'pole at infinity')
    """
    integrand = ParametricIntegrand(f, x)
    N = _regular_integer(integrand)
    T = _Transformed(integrand, N)
    E = T.field
    basis = E.normal_basis()
    orders = E.pole_orders_at_infinity(basis)
    # the functions without poles, sum(c_i w_i) with deg c_i <= -k_i, are
    # the constants of the curve: they must be C (the curve absolutely
    # irreducible), as the criteria below read the places over C-bar
    if sum(max(0, 1 - k) for k in orders) != 1:
        raise ValueError("the constants of the curve are not the rational functions of the parameters")
    g, A, D = _hermite_steps(E, basis, T.integrand_element)
    nonzero = [(a, k) for a, k in zip(A, orders) if a]
    if not nonzero:
        return ParametricCurveIntegral(T, g, False, 'elementary', None)
    remainder = _combination(E, A, D, basis)
    # Trager's criterion: h z^2 integral at infinity
    pole = max(_degree(a) - _degree(D) + k for a, k in nonzero)
    if pole > -2:
        return ParametricCurveIntegral(T, g, True, 'pole at infinity', remainder)
    if _vanishes_above_the_poles(E, A, D, basis):
        return ParametricCurveIntegral(T, g, True, 'first kind', remainder)
    return ParametricCurveIntegral(T, g, None, 'residues', remainder)


def _vanishes_above_the_poles(E: FunctionField[Constant], A: list[CPoly], D: CPoly, basis: list[Element[Constant]]
                              ) -> bool:
    """Whether `A = \\sum_i A_i w_i` vanishes at every place above the
    roots of `D`: `A^n \\in D \\mathcal{O}` (the ramification indices are
    at most `n`), so that the residues of `A/D\\,dz` all vanish."""
    R = E.R
    Kx = E.Kx
    element = E.zero()
    for a, w in zip(A, basis):
        if a:
            element = element + w.scaled(Kx.from_ring(a))
    power = element.power(E.n)
    for c in E.coordinates(power, basis):
        if not c.numer:
            continue
        if densebasic.dup_degree(c.denom) > 0:
            raise ValueError("an element of the integral basis which is not integral")
        if R.rem(c.numer, D):
            return False
    return True


def parametric_curve_reduce(f: ExprLike, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(F, h)`` with ``f == F' + h`` for an algebraic function ``f`` with
    parameters: the elementary part of the Hermite reduction and the
    remaining integrand (zero when the integral is elementary), or
    ``None`` when ``f`` is not such a function.

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.integrals.curves_parametric import parametric_curve_reduce
    >>> x, a = symbols('x a')
    >>> F, h = parametric_curve_reduce((x**3 + a)**Rational(1, 3)/x**2, x)
    >>> F
    -(a + x**3)**(1/3)/x
    """
    try:
        result = integrate_on_parametric_curve(f, x)
        return result.elementary_part(), result.remainder_expr()
    except ValueError:
        return None


def parametric_curve_antiderivative(f: ExprLike, x: Symbol) -> Optional[Expr]:
    """An antiderivative of the algebraic function ``f`` with parameters
    when the Hermite reduction leaves nothing to integrate (valid for the
    values of the parameters at which it is defined), or ``None``."""
    try:
        result = integrate_on_parametric_curve(f, x)
        if result.nonelementary is not False:
            return None
        return result.elementary_part()
    except ValueError:
        return None


def is_nonelementary_on_parametric_curve(f: ExprLike, x: Symbol) -> Optional[bool]:
    """Whether the integral of the algebraic function ``f`` with
    parameters is not elementary for generic values of the parameters:
    ``True`` when proved (Trager's criterion at infinity, or a nonzero
    differential of the first kind), ``False`` when the Hermite reduction
    leaves nothing to integrate, ``None`` when undecided (residues) or
    ``f`` is not such a function."""
    try:
        return integrate_on_parametric_curve(f, x).nonelementary
    except ValueError:
        return None
