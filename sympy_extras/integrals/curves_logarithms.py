r"""The logarithmic part of an integral on a general curve written per
root of the residues: Trager's form `\sum_{T(\alpha) = 0} \alpha \log
v(\alpha)` instead of a sum over a basis of the span of the residues.

:func:`sympy_extras.integrals.curves.integrate_on_curve` finds the
logarithmic part of `\omega = h\,dz` as `\sum_j \beta_j/(n_j m_j) \log
u_j`, `\beta_j` a basis over the rationals of the span `V` of the
residues, `u_j` functions over the splitting field `K` of the residues.
That basis is not stable under the Galois group, so the functions `u_j`
have their coefficients in `K` (a field of degree up to 24) and the
answer, written as the mean over the conjugates of a generator of `K`,
repeats every logarithm `[K : \mathbb{Q}]` times. This module writes the
same integral in the form of the Lazard–Rioboo–Trager algorithm
[Bronstein]_ and of Trager's thesis [Trager]_, chapter 6,

.. math:: \sum_i \sum_{T_i(\alpha) = 0} \frac{\alpha}{n_i m_i}
          \log v_i(\alpha),

`T_i` irreducible over the rationals and `v_i(t)` a function of the
curve whose coefficients are polynomials in `t` with rational
coefficients: one function per class of conjugate residues, over the
field `\mathbb{Q}(\alpha_i)` of one root.

**The decomposition.** The residue divisor `\mathrm{Res} = \sum_P
\rho_P P` is equivariant: `\rho_{\sigma P} = \sigma(\rho_P)` for every
automorphism `\sigma` of the algebraic numbers. The distinct residues
fall into whole orbits, the roots of irreducible polynomials `T`; orbits
are chosen (by increasing degree) until their roots `g_1, \ldots, g_N`
span `V`. Let `\pi: \mathbb{Q}^N \to V`, `e_k \mapsto g_k`, and `P` the
orthogonal projection of `\mathbb{Q}^N` onto the orthogonal complement
of `\ker \pi` (the relations between the roots). The Galois group
permutes the `e_k`, an orthogonal map, and keeps `\ker \pi`: so `P`
commutes with it (Maschke's argument), and `s = P \circ \pi^{-1}`, a
section of `\pi`, is equivariant. With `\lambda_k(v)` the `k`-th
coordinate of `s(v)`,

.. math:: \mathrm{Res} = \sum_P \rho_P P = \sum_k g_k \Delta_k, \qquad
          \Delta_k = \sum_P \lambda_k(\rho_P) P,

each `\Delta_k` has degree zero (`\lambda_k` is linear and the residues
add up to zero), `\Delta_{\sigma k} = \sigma(\Delta_k)`, and `\Delta_k`
is defined over `\mathbb{Q}(g_k)`. Every `\Delta_k` is a rational
combination of the divisors `\delta_j` of the basis `\beta_j`
(`\Delta_k = \sum_j \lambda_k(\beta_j) \delta_j`), so when the integral
is elementary (every `\delta_j` torsion, `n_j \delta_j` principal) the
multiple `M \Delta_k` is principal for `M` the common denominator of the
`\lambda_k(\beta_j)/n_j`: the function `v_k` of divisor `n m_k \Delta_k`
(`m_k` the common denominator of its coefficients, `n` the least divisor
of `M` which works) is found by the linear algebra of
:func:`~sympy_extras.integrals.curves._function_with_divisor` over `K`,
made unique by a leading coefficient one, and then its coefficients lie
in `\mathbb{Q}(g_k)`: they are written as polynomials in `g_k`.

**The check.** The sum `\sum_i \mathrm{Tr}_{\mathbb{Q}(\alpha_i)/\mathbb{Q}}
(\alpha_i/(n_i m_i)\, v_i'/v_i)` is computed exactly by the traces of
:func:`~sympy_extras.integrals.curves._mean_over_conjugates` and compared
with the reduced integrand `h`; any difference (which the argument above
excludes) and any step which fails leaves the integral in its former form.

**The form of each class** (:func:`orbit_expression`): a rational
residue gives the logarithms of the factors of `v`; the roots of a
polynomial which :func:`~sympy_extras.integrals.logsums.written_explicitly`
writes explicitly give one logarithm per root, written with the closed
forms of the roots (one root of each pair `\pm\alpha` with twice the
coefficient when `v(-t) v(t)` is a constant), the conjugate pairs in
real form (:func:`~sympy_extras.integrals.logsums.real_logarithm`) when
every radical is real and positive at some real point; the others a
``RootSum(T, Lambda(t, t*log(v(t))/(n*m)))``. The coefficients of `v`
are made the shortest by a constant factor (a constant of integration),
and the logarithms of the classes with opposite coefficients are put
together (:func:`combined_logarithms`). The search takes at most half of
the time left by an enclosing time limit, and the writing half of what
is left then; the former form is kept otherwise.

Examples
========

>>> from sympy_extras.core import Rational, symbols
>>> from sympy_extras.functions import sqrt
>>> from sympy_extras.integrals.curves import curve_antiderivative
>>> x = symbols('x')
>>> curve_antiderivative(sqrt(x**2 + 1)/(x**4 + 1), x)
RootSum(128*_t**4 + 16*_t**2 + 1, Lambda(_t, _t*log((-48*_t**3*x**2 - 16*_t**3 - 2*_t*x**2 + x*sqrt(x**2 + 1))/(16*_t**2*x**2 + x**2 + 1))/2))
>>> curve_antiderivative(1/(x*(x**3 + 1)**Rational(1, 3)), x)
log((x**3 + 1)**(1/3) - 1)/3 - log((x**3 + 1)**(2/3) + (x**3 + 1)**(1/3) + 1)/6 + sqrt(3)*atan(sqrt(3)*(x**3 + 1)**(1/3)/((x**3 + 1)**(1/3) + 2))/3

References
==========

.. [Bronstein] M. Bronstein, *Symbolic Integration I*, 2nd ed.,
   Springer, 2005, sections 2.5 and 2.6 (the sum over the roots of the
   Rothstein–Trager resultant); *Symbolic integration tutorial*, ISSAC
   1998, section 2 (the logarithmic part over a basis of the span of the
   residues).
.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984, chapters 5 and 6.
.. [Serre] J.-P. Serre, *Linear representations of finite groups*,
   Springer, 1977, section 1.3 (an invariant complement by an invariant
   scalar product).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, lcm
from typing import Final, Optional
from weakref import WeakKeyDictionary

from sympy_extras._numeric import reliable_complex
from sympy_extras._timeout import attempt, remaining_time
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic
from sympy_extras.core.function import expand
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Log, log
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.fractionfield import FracElement, FractionField
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.functionfields import Element, FunctionField
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.puiseux import RATIONALS, Embedding, Number, in_subfield, minimal_polynomial_of

from .curves import (CurveIntegral, FactorKey, KPoly, _LogTerm, _Reduced, _Transformed, _combination,
                     _function_with_divisor, _mean_over_conjugates, _normal_basis, _number_expr, _orders_needed, _places,
                     _poly_expr, _rational_coordinates)
from .logsums import (RealRadicals, expression_sum, normal_radicals, real_logarithm, root_field, rootsum_choice,
                      written_explicitly)

__all__ = ['OrbitLogarithm', 'per_root_logarithms', 'per_root_expression', 'orbit_expression', 'real_radicals',
           'logarithm_parts', 'real_logarithms', 'combined_logarithms']


class OrbitLogarithm:
    """The logarithms of the residues which are the roots of the monic
    irreducible ``polynomial`` `T`: `\\sum_{T(r) = 0} \\text{scale}\\, r
    \\log v(r)`, `v = \\text{numerator}/\\text{denominator}` a function
    of the curve in `z` over ``field`` `= \\mathbb{Q}[t]/(T)` (the
    rationals when `T` is linear, ``root`` its root). ``antisymmetric``:
    `T` is even and `v(-t) v(t)` is a constant, so that the logarithms
    of `r` and `-r` are opposite up to a constant."""

    __slots__ = ('polynomial', 'field', 'root', 'scale', 'numerator', 'denominator', 'antisymmetric')

    def __init__(self, polynomial: list[Fraction], field: AlgebraicField, root: Optional[Fraction], scale: Fraction,
                 numerator: Element[Number], denominator: KPoly, antisymmetric: bool) -> None:
        self.polynomial: Final[list[Fraction]] = polynomial
        self.field: Final[AlgebraicField] = field
        self.root: Final[Optional[Fraction]] = root
        self.scale: Final[Fraction] = scale
        self.numerator: Final[Element[Number]] = numerator
        self.denominator: Final[KPoly] = denominator
        self.antisymmetric: Final[bool] = antisymmetric


# The equivariant decomposition of the residue divisor

def _key(value: Number) -> tuple[Fraction, ...]:
    return tuple(value)


class _Split:
    """The generators `g_k` (whole orbits of residues, elements of `K`)
    and the projection `P` orthogonal to their relations: the coordinate
    `\\lambda_k(v)` of the equivariant section `s(v) = P a`, `a` any
    coordinates of `v` in the generators."""

    def __init__(self, generators: list[Number], K: AlgebraicField) -> None:
        self.generators: Final[list[Number]] = generators
        self.K: Final[AlgebraicField] = K
        vectors = [_rational_coordinates(g, K) for g in generators]
        self.vectors: Final[list[list[Fraction]]] = vectors
        N = len(generators)
        # the relations: a with sum_k a_k g_k = 0
        rows = [[vectors[k][i] for k in range(N)] for i in range(K.degree)]
        relations = QQ.nullspace(rows, N) if N else []
        projection = [[Fraction(int(i == j)) for j in range(N)] for i in range(N)]
        if relations:
            # P = I - B (B^T B)^(-1) B^T, the rows of B^T the relations
            gram = [[sum((a * b for a, b in zip(u, v)), Fraction(0)) for v in relations] for u in relations]
            inverse = _inverse(gram)
            # C = (B^T B)^(-1) B^T
            C = [[sum((inverse[p][q] * relations[q][j] for q in range(len(relations))), Fraction(0))
                  for j in range(N)] for p in range(len(relations))]
            for i in range(N):
                for j in range(N):
                    correction = sum((relations[p][i] * C[p][j] for p in range(len(relations))), Fraction(0))
                    if correction:
                        projection[i][j] -= correction
        self.projection: Final[list[list[Fraction]]] = projection
        self._sections: dict[tuple[Fraction, ...], Optional[list[Fraction]]] = {}

    def section(self, value: Number) -> Optional[list[Fraction]]:
        """`s(v)`, ``None`` when `v` is not in the span of the generators."""
        key = _key(value)
        if key in self._sections:
            return self._sections[key]
        N = len(self.generators)
        target = _rational_coordinates(value, self.K)
        equations: list[dict[int, Fraction]] = []
        for i in range(self.K.degree):
            row = {k: self.vectors[k][i] for k in range(N) if self.vectors[k][i]}
            if target[i]:
                row[N] = target[i]
            if row:
                equations.append(row)
        a = [Fraction(0)] * N
        result: Optional[list[Fraction]] = None
        for row in QQ.sparse_echelon(equations):
            pivot = min(row)
            if pivot == N:
                break
            a[pivot] = row.get(N, Fraction(0))
        else:
            result = [sum((p * c for p, c in zip(line, a) if c), Fraction(0)) for line in self.projection]
        self._sections[key] = result
        return result

    def coefficient(self, k: int, value: Number) -> Optional[Fraction]:
        """`\\lambda_k(v)`."""
        if not value:
            return Fraction(0)
        s = self.section(value)
        return None if s is None else s[k]


def _inverse(A: list[list[Fraction]]) -> list[list[Fraction]]:
    """The inverse of the invertible square matrix ``A`` (Gauss–Jordan)."""
    n = len(A)
    M = [list(row) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c])
        M[c], M[p] = M[p], M[c]
        pivot = M[c][c]
        M[c] = [a / pivot for a in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                factor = M[r][c]
                M[r] = [a - factor * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def _orbits(residues: list[Number], K: AlgebraicField
            ) -> Optional[tuple[list[Number], list[tuple[list[Fraction], int]]]]:
    """The generators (whole orbits of distinct nonzero residues, by
    increasing degree of their minimal polynomials, each orbit kept when
    it is not in the span of those before) and, for each orbit kept, its
    minimal polynomial and the position of its first root among the
    generators; ``None`` when an orbit is not complete (the residues at
    the places are not closed under conjugation)."""
    groups: dict[tuple[Fraction, ...], list[Number]] = {}
    seen: set[tuple[Fraction, ...]] = set()
    for value in residues:
        if not value or _key(value) in seen:
            continue
        seen.add(_key(value))
        groups.setdefault(tuple(minimal_polynomial_of(value, K)), []).append(value)
    for polynomial, members in groups.items():
        if len(members) != len(polynomial) - 1:
            return None
    order = sorted(groups, key=lambda p: (len(p), [abs(c) for c in p], list(p)))
    generators: list[Number] = []
    vectors: list[list[Fraction]] = []
    chosen: list[tuple[list[Fraction], int]] = []
    rank = 0
    for polynomial in order:
        first = groups[polynomial][0]
        candidate = vectors + [_rational_coordinates(first, K)]
        if _rank(candidate) > rank:
            chosen.append((list(polynomial), len(generators)))
            for value in groups[polynomial]:
                generators.append(value)
                vectors.append(_rational_coordinates(value, K))
            rank = _rank(vectors)
    return generators, chosen


def _rank(vectors: list[list[Fraction]]) -> int:
    return len(QQ.sparse_echelon([{j: c for j, c in enumerate(v) if c} for v in vectors]))


def _divisors_of(M: int) -> list[int]:
    divisors = [1]
    for prime, exponent in factorint(M).items():
        divisors = [d * prime**e for d in divisors for e in range(exponent + 1)]
    return sorted(divisors)


def per_root_logarithms(T: _Transformed, reduced: _Reduced, logs: list[_LogTerm], K: AlgebraicField
                        ) -> Optional[list[OrbitLogarithm]]:
    """The logarithmic part of the reduced integrand per class of
    conjugate residues (see the module docstring), from the complete
    logarithmic part ``logs`` over the splitting field ``K`` of the
    residues found by
    :func:`~sympy_extras.integrals.curves.integrate_on_curve`, or ``None``
    when a step fails or the exact check does not hold."""
    E = T.field
    basis, orders = _normal_basis(E)
    precision: dict[FactorKey, int] = {}
    try:
        places = _places(T, basis, reduced, K, precision)
        residues = [place.residue_in() for place in places]
    except ValueError:
        return None
    found = _orbits(residues, K)
    if found is None:
        return None
    generators, chosen = found
    split = _Split(generators, K)
    E_K = FunctionField(E.curve, E.x, E.y, K)
    terms: list[OrbitLogarithm] = []
    for polynomial, index in chosen:
        values: list[Fraction] = []
        for value in residues:
            q = split.coefficient(index, value)
            if q is None:
                return None
            values.append(q)
        m = 1
        for q in values:
            m = lcm(m, q.denominator)
        # a multiple of the order of the divisor in the Jacobian, from the
        # functions of the divisors of the basis
        bound = 1
        exponents: list[Fraction] = []
        for term in logs:
            q = split.coefficient(index, term.beta)
            if q is None:
                return None
            exponents.append(q / (term.m * term.n))
            bound = lcm(bound, exponents[-1].denominator)
        function: Optional[tuple[Element[Number], KPoly]] = None
        n = 1
        if bound == m:
            # the least multiple with integral coefficients is principal: its
            # function is the product of the powers of the functions of the
            # basis, without the linear algebra
            function = _product(logs, [int(e * bound) for e in exponents])
        for n in [] if function is not None else _divisors_of(bound):
            coefficients = [int(q * m) for q in values]
            needed = _orders_needed(E, basis, places, coefficients, n, K)
            if any(order > precision.get(G, 0) for G, order in needed.items()):
                for G, order in needed.items():
                    precision[G] = max(precision.get(G, 0), order)
                try:
                    places = _places(T, basis, reduced, K, precision)
                    residues = [place.residue_in() for place in places]
                except ValueError:
                    return None
                values = []
                for value in residues:
                    q_ = split.coefficient(index, value)
                    if q_ is None:
                        return None
                    values.append(q_)
                coefficients = [int(q * m) for q in values]
            try:
                function = _function_with_divisor(T, basis, orders, places, coefficients, n, K, E_K)
            except ValueError:
                return None
            if function is not None:
                break
        if function is None:
            return None
        term_ = _in_root_field(function[0], function[1], polynomial, generators[index], K, E)
        if term_ is None:
            return None
        numerator, denominator, L = term_
        antisymmetric = False
        if len(polynomial) >= 3 and all(not c for c in polynomial[1::2]):
            opposite = K.neg(generators[index])
            if opposite in generators:
                j = generators.index(opposite)
                antisymmetric = all(split.coefficient(j, value) == -q for value, q in zip(residues, values))
        root = -polynomial[1] if len(polynomial) == 2 else None
        terms.append(OrbitLogarithm(polynomial, L, root, Fraction(1, n * m), numerator, denominator, antisymmetric))
    if not _checked(terms, _combination(E, reduced.numerators, reduced.D, basis)):
        return None
    return terms


def _product(logs: list[_LogTerm], exponents: list[int]) -> Optional[tuple[Element[Number], KPoly]]:
    """`\\prod_j u_j^{e_j}` for the functions `u_j = N_j/\\text{den}_j`
    of ``logs`` and the integers ``exponents`` `e_j`, as a function and
    the denominator one; ``None`` when an inverse does not exist."""
    result: Optional[Element[Number]] = None
    for term, e in zip(logs, exponents):
        if e == 0:
            continue
        field = term.N.field
        u = term.N.scaled(field.Kx.invert(field.Kx.from_ring(term.den)))
        if e < 0:
            try:
                u = u.inverse()
            except (ValueError, ZeroDivisionError):
                return None
        power = u.power(abs(e))
        result = power if result is None else result * power
    if result is None:
        return None
    return result, [result.field.K.one]


def _in_root_field(N: Element[Number], den: KPoly, polynomial: list[Fraction], alpha: Number, K: AlgebraicField,
                   E: FunctionField[Number]) -> Optional[tuple[Element[Number], KPoly, AlgebraicField]]:
    """The function `N/\\text{den}` over `K`, made unique by a leading
    coefficient one, with its coefficients written in the field
    `\\mathbb{Q}[t]/(T)` of the root ``alpha`` (``None`` when one is not
    in it)."""
    lead = next((c.numer[0] for c in N.coefficients if c.numer), None)
    if lead is None:
        return None
    Kz = FractionField(PolynomialRing(K, E.x.name))
    N = N.scaled(Kz.from_ring([K.invert(lead)]))
    if len(polynomial) == 2:
        L = RATIONALS
        into = Embedding(RATIONALS, K)
    else:
        L = root_field(polynomial, Dummy('t'))
        into = Embedding(L, K, alpha)

    def converted(p: KPoly) -> Optional[KPoly]:
        result: KPoly = []
        for c in p:
            value = in_subfield(c, K, into)
            if value is None:
                return None
            result.append(value)
        return result

    E_L = E if L.degree == 1 else FunctionField(E.curve, E.x, E.y, L)
    coefficients: list[FracElement[Number]] = []
    for c in N.coefficients:
        numerator = converted(c.numer)
        denominator_ = converted(c.denom)
        if numerator is None or denominator_ is None:
            return None
        coefficients.append(FracElement(numerator, denominator_))
    den_L = converted(den)
    if den_L is None:
        return None
    return Element(E_L, coefficients), den_L, L


def _checked(terms: list[OrbitLogarithm], h: Element[Number]) -> bool:
    """Whether the logarithmic derivatives of the terms, summed over the
    roots by the traces, add up to the reduced integrand ``h`` exactly."""
    E = h.field
    total = E.zero()
    for term in terms:
        L = term.field
        E_L = term.numerator.field
        Lz = E_L.Kx
        v = term.numerator.scaled(Lz.invert(Lz.from_ring(term.denominator)))
        if v.is_zero():
            return False
        dlog = v.derivative() * v.inverse()
        if L.degree == 1:
            root = term.root if term.root is not None else Fraction(0)
            scale = L.from_rational(root * term.scale)
            total = total + Element(E, dlog.scaled(Lz.from_ring([scale])).coefficients)
        else:
            scale = L.mul(L.alpha, L.from_rational(term.scale))
            mean = _mean_over_conjugates(dlog.scaled(Lz.from_ring([scale])), E)
            total = total + mean.scaled(E.Kx.from_ring([[Fraction(L.degree)]]))
    return (total - h).is_zero()


# The expressions

def real_radicals(T: _Transformed) -> RealRadicals:
    """The real symbols standing for `x` and the radicals of the
    integrand (:class:`~sympy_extras.integrals.logsums.RealRadicals`)."""
    integrand = T.integrand
    X = Dummy('x', real=True)
    symbols_: dict[Basic, Basic] = {integrand.x: X}
    radicals: list[tuple[Symbol, Expr, int, Expr]] = []
    for g in integrand.generators:
        W = Dummy('w', real=True)
        radicals.append((W, g.base.xreplace(symbols_), g.q, g.original))
        symbols_[g.symbol] = W
    return RealRadicals(integrand.x, X, radicals)


def logarithm_parts(T: _Transformed, numerator: Element[Number], denominator: KPoly, L: AlgebraicField, theta: Expr,
                    real: RealRadicals) -> tuple[Expr, Expr]:
    """``(U, V)`` with `U/V` the function ``numerator/denominator`` (in
    `z`, coefficients in ``L``) in `x` and the radicals, written with the
    real symbols of ``real`` and with ``theta`` for the generator of ``L``:
    `U` a polynomial in `x` and the radicals, `V` in `x` (the coordinates
    in the monomials of the radicals over a common denominator, as
    :meth:`~sympy_extras.integrals.curves.AlgebraicIntegrand.radicals_expr`
    writes them)."""
    E_L = numerator.field
    Lz = E_L.Kx
    v = numerator.scaled(Lz.invert(Lz.from_ring(denominator)))
    unit = Lz.from_ring(T.field.unit)
    integrand = T.integrand
    R: PolynomialRing[Number] = PolynomialRing(L, integrand.x.name)
    Lx: FractionField[Number] = FractionField(R)
    coordinates: list[FracElement[Number]] = []
    scale = Lz.one
    for c in v.coefficients:
        # the coefficient of y^i: c_i a_z^i, in x
        coordinates.append(T.to_x(Lz.mul(c, scale), L))
        scale = Lz.mul(scale, unit)
    totals: list[FracElement[Number]] = []
    for j in range(len(integrand.algebra.monomials)):
        total = Lx.zero
        for i, c in enumerate(coordinates):
            p = integrand.power_matrix[i][j]
            if c.numer and p.numer:
                total = Lx.add(total, Lx.mul(c, p))
        totals.append(total)
    common = R.one
    for c in totals:
        if c.numer:
            common = R.lcm(common, c.denom)
    X = real.X
    monomials: list[tuple[int, ...]] = []
    coefficients: list[KPoly] = []
    for monomial, c in zip(integrand.algebra.monomials, totals):
        if c.numer:
            monomials.append(monomial)
            coefficients.append(R.exquo(R.mul(c.numer, common), c.denom))
    # (the logarithm is defined up to a constant factor of the numerator
    # and of the denominator: the shortest coefficients)
    coefficients = _shortest(coefficients, L)
    common = _shortest([common], L)[0]
    parts: list[Expr] = []
    for monomial, coefficient in zip(monomials, coefficients):
        product = mul(*[pow(W, Integer(e)) for (W, _, _, _), e in zip(real.radicals, monomial)])
        parts.append(mul(_poly_expr(coefficient, X, L, theta), product))
    return add(*parts), _poly_expr(common, X, L, theta)


def _size(polys: list[KPoly]) -> int:
    """The number of digits of the coefficients."""
    total = 0
    for p in polys:
        for c in p:
            for a in c:
                if a:
                    total += len(str(a.numerator)) + len(str(a.denominator)) + 1
    return total


def _primitive(polys: list[KPoly]) -> list[KPoly]:
    """``polys`` times the positive rational which makes the coordinates
    of their coefficients coprime integers."""
    denominator = 1
    numerator = 0
    for p in polys:
        for c in p:
            for a in c:
                if a:
                    denominator = lcm(denominator, a.denominator)
                    numerator = gcd(numerator, a.numerator)
    if numerator == 0:
        return polys
    scale = Fraction(denominator, numerator)
    if scale == 1:
        return polys
    return [[[a * scale for a in c] for c in p] for p in polys]


def _shortest(polys: list[KPoly], L: AlgebraicField) -> list[KPoly]:
    """``polys`` times the constant of ``L`` among one and the inverses of
    their leading and trailing coefficients which gives the shortest
    coefficients, made coprime integers."""
    best = _primitive(polys)
    best_size = _size(best)
    candidates: list[Number] = []
    for p in polys:
        for c in (p[0], p[-1]) if p else ():
            if c and not L.is_one(c) and c not in candidates:
                candidates.append(c)
    for c in candidates:
        inverse = L.invert(c)
        candidate = _primitive([[L.mul(a, inverse) if a else a for a in p] for p in polys])
        size = _size(candidate)
        if size < best_size:
            best, best_size = candidate, size
    return best


def _closed_roots(polynomial: list[Fraction]) -> Optional[list[Expr]]:
    """The roots of the monic irreducible ``polynomial`` in closed form,
    or ``None`` when they are not all found."""
    t = Dummy('t')
    d = len(polynomial) - 1
    expression = add(*[mul(Rational(c.numerator, c.denominator), pow(t, Integer(d - i)))
                       for i, c in enumerate(polynomial) if c])
    found = roots(expression, t, multiple=True)
    if not isinstance(found, list) or len(found) != d or any(r.has(t) for r in found):
        return None
    return found


def _expanded_parts(T: _Transformed, term: OrbitLogarithm, theta: Expr, real: RealRadicals) -> tuple[Expr, Expr]:
    """:func:`logarithm_parts` of the class at the root ``theta``,
    expanded, the powers of integers written alike
    (:func:`~sympy_extras.integrals.logsums.normal_radicals`)."""
    U, V = logarithm_parts(T, term.numerator, term.denominator, term.field, theta, real)
    return normal_radicals(expand(U)), normal_radicals(expand(V))


def orbit_expression(term: OrbitLogarithm, T: _Transformed, choice: Optional[bool], real: RealRadicals,
                     real_form: bool) -> Optional[Expr]:
    """The logarithms of ``term`` as an expression in `x` and the
    radicals: one logarithm for a rational residue; a ``RootSum`` when
    :func:`~sympy_extras.integrals.logsums.written_explicitly` (with the
    option ``choice``) does not write the roots explicitly; otherwise one
    logarithm per root in closed form (per pair `\\pm r` of an
    antisymmetric class), in real form when ``real_form`` and the root is
    not real; ``None`` when the roots have no closed form."""
    polynomial = term.polynomial
    scale = Rational(term.scale.numerator, term.scale.denominator)
    if term.root is not None:
        U, V = logarithm_parts(T, term.numerator, term.denominator, term.field, Integer(0), real)
        coefficient = term.root * term.scale
        # the logarithms of the factors of the numerator and the denominator
        # (constants of integration apart), so that they cancel with those
        # of the other classes
        return _distributed(Rational(coefficient.numerator, coefficient.denominator),
                            real.back(add(real.log_of_factors(U), mul(Integer(-1), real.log_of_factors(V)))))
    if not written_explicitly(polynomial, choice):
        t = term.field.alpha_expr
        if not isinstance(t, Symbol):
            return None
        U, V = _expanded_parts(T, term, t, real)
        return expression_sum(polynomial, t, mul(scale, t, log(real.back(_quotient(U, V)))))
    closed = _closed_roots(polynomial)
    if closed is None:
        return None
    values: list[complex] = []
    for root in closed:
        value = reliable_complex(root, 20)
        if value is None:
            return None
        values.append(value)
    selected: list[int] = list(range(len(closed)))
    weight: Expr = scale
    if term.antisymmetric:
        # one root of each pair +-r: the positive real part, or the
        # positive imaginary part on the imaginary axis
        selected = [i for i, z in enumerate(values) if z.real > 1e-12 or (abs(z.real) <= 1e-12 and z.imag > 0)]
        if 2 * len(selected) != len(closed):
            selected = list(range(len(closed)))
        else:
            weight = mul(Integer(2), scale)
    done: set[int] = set()
    total: list[Expr] = []
    for i in selected:
        if i in done:
            continue
        done.add(i)
        r, z = closed[i], values[i]
        U, V = _expanded_parts(T, term, r, real)
        if real_form and abs(z.imag) > 1e-12:
            conjugate = next((j for j in selected if j not in done and abs(values[j] - z.conjugate()) < 1e-9), None)
            multiplier = weight
            if conjugate is not None:
                done.add(conjugate)
                multiplier = mul(Integer(2), weight)
            found = real_logarithm(mul(multiplier, r), U, V, real)
            if found is not None:
                total.append(found)
                continue
            if conjugate is not None:
                done.discard(conjugate)
        total.append(_distributed(mul(weight, r), real.back(add(real.log_of_factors(U),
                                                                 mul(Integer(-1), real.log_of_factors(V))))))
    return normal_radicals(add(*total))


def _distributed(c: Expr, e: Expr) -> Expr:
    """``c*e`` with ``c`` distributed over the terms of the sum ``e``."""
    return add(*[mul(c, term) for term in Add.make_args(e)])


def _quotient(U: Expr, V: Expr) -> Expr:
    """``U/V`` (coprime: the coordinates over their least common
    denominator)."""
    return U if V == Integer(1) else mul(U, pow(V, Integer(-1)))


#: the classes of a curve integral, computed once (``None`` inside when
#: the form per root was not found)
_CLASSES: Final[WeakKeyDictionary[CurveIntegral, tuple[Optional[list[OrbitLogarithm]]]]] = WeakKeyDictionary()


def per_root_expression(integral: CurveIntegral) -> Optional[Expr]:
    """The logarithmic part of the integral ``integral`` (found, nothing
    left) per class of conjugate residues, each class written by
    :func:`orbit_expression` with the option of
    :func:`~sympy_extras.integrals.logsums.rootsum_form`; ``None`` when
    that form is not found or a class has no form (no closed form of its
    roots with the explicit form forced)."""
    cached = _CLASSES.get(integral)
    if cached is None:
        # a form of the answer already found: half of the time left at
        # most, the former form otherwise
        cached = (attempt(lambda: per_root_logarithms(integral.transformed, integral.reduced, integral.logs,
                                                      integral.residue_field), _share(), native=True),)
        _CLASSES[integral] = cached
    terms = cached[0]
    if terms is None:
        return None
    T = integral.transformed
    choice = rootsum_choice()

    def written() -> Optional[Expr]:
        real = real_radicals(T)
        parts: list[Expr] = []
        for term in terms:
            found = orbit_expression(term, T, choice, real, True)
            if found is None:
                return None
            parts.append(found)
        return combined_logarithms(add(*parts))
    return attempt(written, _share(), native=True)


def combined_logarithms(e: Expr) -> Expr:
    """The sum ``e`` with the logarithms of the same coefficient and
    opposite signs written as the logarithm of a quotient, ``c*log(A) -
    c*log(B)`` as ``c*log(A/B)`` (the same derivative: they differ by a
    constant on each interval where neither crosses a branch cut); the
    other terms as they are.

    >>> from sympy_extras.core import Symbol, sqrt
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.integrals.curves_logarithms import combined_logarithms
    >>> x = Symbol('x')
    >>> combined_logarithms(sqrt(6)*log(x + 1)/4 - sqrt(6)*log(x - 1)/4 + log(x))
    log(x) + sqrt(6)*log((x + 1)/(x - 1))/4
    """
    groups: dict[Expr, tuple[list[Expr], list[Expr]]] = {}
    others: list[Expr] = []
    for term in Add.make_args(e):
        factors = Mul.make_args(term)
        logarithms = [f for f in factors if isinstance(f, Log)]
        if len(logarithms) != 1:
            others.append(term)
            continue
        coefficient = mul(*[f for f in factors if not isinstance(f, Log)])
        if coefficient.free_symbols:
            others.append(term)
            continue
        argument = logarithms[0].args[0]
        if not isinstance(argument, Expr):
            others.append(term)
            continue
        negated = mul(Integer(-1), coefficient)
        if negated in groups:
            groups[negated][1].append(argument)
        else:
            groups.setdefault(coefficient, ([], []))[0].append(argument)
    for coefficient, (positive, negative) in groups.items():
        if positive and negative:
            if coefficient.could_extract_minus_sign():
                coefficient, positive, negative = mul(Integer(-1), coefficient), negative, positive
            others.append(mul(coefficient, log(mul(*positive, pow(mul(*negative), Integer(-1))))))
        else:
            others.extend(mul(coefficient, log(a)) for a in positive)
            others.extend(mul(Integer(-1), coefficient, log(a)) for a in negative)
    return add(*others)


def _share() -> Optional[float]:
    """Half of the time left by the enclosing time limit (none without)."""
    left = remaining_time()
    return None if left is None else left / 2


def real_logarithms(T: _Transformed, logs: list[_LogTerm], K: AlgebraicField, theta: Expr) -> Optional[Expr]:
    """The real part of the logarithms ``logs`` over the basis of the span
    of the residues (`\\sum_j \\beta_j/(n_j m_j) \\log u_j`, the generator
    of ``K`` written ``theta``) where the integrand is real
    (:func:`~sympy_extras.integrals.logsums.real_logarithm`, term by
    term), or ``None`` when one is not separated or no real domain is
    found."""
    real = real_radicals(T)
    parts: list[Expr] = []
    for term in logs:
        c = mul(_number_expr(term.beta, K, theta), Rational(1, term.n * term.m))
        U, V = logarithm_parts(T, term.N, term.den, K, theta, real)
        found = real_logarithm(c, U, V, real)
        if found is None:
            return None
        parts.append(found)
    return add(*parts)
