r"""The logarithmic part of Trager's algorithm on a curve with symbolic
parameters: the residues algebraic over the field `C = \mathbb{Q}(a, b,
\ldots)` of the parameters, the divisors of the residues and the
functions with a multiple of them as divisor, over a finite extension of
`C`.

:mod:`sympy_extras.integrals.curves_parametric` reduces the integrand by
Hermite's method to `h = \sum_i A_i w_i/D` in an integral basis `w`
normal at infinity of the curve `F(z, y) = 0` over `C` (`x = N + 1/z`,
`D` squarefree, `h\,dz` without pole above `z = \infty`). This module
computes the rest of Trager's algorithm [Trager]_, [Bronstein]_ with the
field of constants `C`, without the Puiseux expansions of the rational
case (whose number fields are over the rationals):

1. **Unramified poles.** Let `\Delta` be the discriminant of the
   integral basis (`\det \operatorname{Tr}(w_i w_j)`, whose roots are
   the branch points) and `D = D_0 D_1` with `D_1 = \gcd(D, \Delta)`.
   Above the roots of `D_0` the places are unramified, so `B = O/D_0 O`
   (`O = \bigoplus_i C[z] w_i`, multiplied by the table of the basis)
   is a product of the residue fields of those places, an étale algebra,
   and `O/D_0^r O` the product of the local rings modulo `\pi^r`. The
   places above the roots of `D_1` must carry no residue: `A = \sum_i
   A_i w_i` vanishes at all of them, `A^n \in D_1 O`; otherwise nothing
   is decided here.
2. **Residues.** At a place `P` above a root `z_0` of `D_0`, `z - z_0`
   is a local parameter and the residue of `h\,dz` is `\alpha(P)` for
   `\alpha = A/D' \bmod D_0 \in B`. The residues are the eigenvalues of
   the multiplication by `\alpha` on `B`, the roots of its
   characteristic polynomial `R(t) \in C[t]`.
3. **The field of the residues** `K` is the splitting field of `R` over
   `C`, built by primitive elements: a root `\rho` of an irreducible
   factor `g` over `K` is adjoined as `\theta' = \rho + s\theta`, whose
   minimal polynomial over `C` is that of the multiplication by
   `\theta'` on `K[t]/(g)` (when it has full degree), with the matrix
   between the powers of `\theta'` and the tower basis `\theta^i \rho^j`
   (the embedding, and the expression of the elements in the tower).
   Polynomials over `K` are factored by Trager's norms: `N_s(t) =
   \operatorname{Norm}_{K/C} g(t - s\theta)` (the characteristic
   polynomial of the multiplication by `t` on `K[t]/(g(t - s\theta))`),
   squarefree for a suitable `s`, is factored over `C` (the
   multivariate factorisation over the rationals and Gauss's lemma),
   and `g = \prod_q \gcd(g(t), q(t + s\theta))`.
4. **The divisors.** A basis `\beta_j` of the span of the residues over
   the rationals (their coordinates in `K` over `C`, cleared of
   denominators, compared coefficient by coefficient in the parameters)
   gives the divisors `\delta_j = \sum_\rho c_{j\rho} [\rho]` of degree
   zero, `[\rho]` the sum of the places of residue `\rho`. With
   `e_\rho \in B \otimes K` the idempotent of those places (Lagrange's
   interpolation of the eigenvalues of `\alpha`, lifted modulo `D_0^r`
   by Newton's iteration `e \leftarrow 3e^2 - 2e^3`), `\operatorname{ord}_P
   N \ge r` at the places of residue `\rho` is `N e_\rho = 0` in `O/D_0^r
   O`, a set of linear equations over `K`. A function `u = N/D_0^k` with
   divisor `n \delta_j` is sought as `N = \sum_i N_i w_i`, `\deg N_i \le
   k \deg D_0 - k_i` (no pole above `z = \infty`, `k_i` the pole orders of
   the basis there), `\operatorname{ord} N \ge n c_{j\rho} + k` at the
   places of residue `\rho`: a nonzero solution has exactly that divisor
   (the degrees being zero).
5. **The torsion.** On a curve of genus zero every divisor of degree zero
   over `K` is principal over `K` (Hilbert's theorem 90), so `n = 1`.
   Otherwise the order of `\delta_j` is read at a *good specialisation*
   `a_0` of the parameters: the plane curve keeps its total degree, stays
   absolutely irreducible and keeps its genus, so that the family has
   constant `\delta`-invariant and a simultaneous normalisation
   [Teissier]_, [ChiangHsiehLipman]_, a smooth family of curves: the
   Jacobian has good reduction at the place of `K` above `a_0`, and the
   reduction is injective on the torsion (residue characteristic zero:
   the kernel of the reduction is a formal group, torsion free); `D_0`
   stays squarefree and away from the discriminant, the minimal
   polynomial of `K` squarefree and the residues distinct, so the places
   of residue `\rho` reduce to those of residue `\rho(a_0)` and
   `\delta_j(a_0)` is the reduction of `\delta_j`. Its order `m_0` is
   found by the same linear algebra over the number field of the place
   (the multiples bounded by the reduction modulo primes of
   :mod:`sympy_extras.integrals.curves_torsion`); then `\delta_j` is
   torsion exactly when `m_0 \delta_j` is principal. A `\delta_j(a_0)`
   with no principal multiple up to the bound, or a generic
   `\delta_j` not principal at `m_0`, is not torsion: the integral is
   **not elementary** (Trager's theorem).
6. **The check.** `h - \sum_j \beta_j/(n_j m_j)\, u_j'/u_j` is computed in
   the function field over `K`: zero, the integral is elementary;
   otherwise it is a nonzero differential of the first kind and the
   integral is **not elementary**.

Every verdict is for generic values of the parameters (the computation
is over the field `C` of rational functions of the parameters), the
convention of :mod:`sympy_extras.integrals.curves_parametric`.

The module works on the typed domains and imports no SymPy.

References
==========

.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984 (residues, divisors and the torsion test,
   chapters 5 and 6; factorisation over algebraic extensions by norms).
.. [Bronstein] M. Bronstein, *Symbolic integration tutorial*, ISSAC 1998,
   section 2.
.. [Teissier] B. Teissier, *Résolution simultanée I, II*, Lecture Notes
   in Mathematics 777, Springer, 1980 (a family of reduced curves with
   constant `\delta` has a simultaneous normalisation).
.. [ChiangHsiehLipman] H.-J. Chiang-Hsieh, J. Lipman, *A numerical
   criterion for simultaneous normalization*, Duke Math. J. 133 (2006),
   347--390.
.. [Cohen] H. Cohen, *A course in computational algebraic number
   theory*, Springer, 1993, algorithm 2.2.9 (the characteristic
   polynomial through the Hessenberg form).
"""
from __future__ import annotations

import random
from fractions import Fraction
from math import lcm
from typing import Callable, Final, Generic, Optional, TypeVar

from sympy_extras.core.add import add
from sympy_extras.core.expr import Expr
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.polys import densearith, densebasic, densetools
from sympy_extras.polys.domains.domain import Domain
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.domains.fractionfield import FracElement
from sympy_extras.polys.domains.polynomialring import PolynomialRing
from sympy_extras.polys.domains.quotientfield import QuotientField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.domains.sparsefractionfield import SparseFracElement, SparseFractionField
from sympy_extras.polys.euclidtools import dup_gcd, dup_invert
from sympy_extras.polys.functionfields import Element, FunctionField
from sympy_extras.polys.galoistools import gf_factor_sqf
from sympy_extras.polys.polytools import cancel, factor_list
from sympy_extras.polys.polyutils import dict_from_expr
from sympy_extras.polys.rings import PolyElement
from sympy_extras.polys.sqfreetools import dup_sqf_part
from sympy_extras.simplify.radsimp import fraction

from .curves_torsion import genus_of_orders, torsion_bound

__all__ = ['ResidueField', 'LogarithmicTerm', 'LogarithmicPart', 'logarithmic_part', 'RESIDUE_FIELD_DEGREE']

T = TypeVar('T')
V = TypeVar('V')

#: an element of the field `C` of the parameters
Constant = SparseFracElement[Fraction]

#: a polynomial over `C`, highest degree first
CPoly = list[Constant]

#: an element of a finite extension `K = C[\theta]/(m)`: a polynomial in
#: `\theta` over `C` of degree below `[K : C]`, highest degree first
KElement = list[Constant]

#: a polynomial over `K`, highest degree first
KPoly = list[KElement]

#: a matrix by rows
Matrix = list[list[T]]

#: the largest degree over `C` of the field of the residues built
RESIDUE_FIELD_DEGREE: Final = 12

#: the multiples of a divisor tried at a specialisation without a bound
#: on the torsion (Mazur's bound for the elliptic curves over the
#: rationals)
TORSION_BOUND: Final = 12

#: the specialisations of the parameters tried for the torsion
SPECIALISATIONS: Final = 12

#: the values of a single parameter tried first
_VALUES: Final = [2, 3, -2, 5, -3, 7, 4, -5, 11, 6, -7, 13]


# Linear algebra over a field

def _is_zero_row(row: list[T], F: Domain[T]) -> bool:
    return all(F.is_zero(c) for c in row)


def _inverse_matrix(M: Matrix[T], F: Domain[T]) -> Optional[Matrix[T]]:
    """The inverse of the square matrix ``M`` over the field ``F`` by
    Gauss–Jordan elimination, ``None`` when it is singular."""
    n = len(M)
    work = [list(row) + [F.one if i == j else F.zero for j in range(n)] for i, row in enumerate(M)]
    for column in range(n):
        pivot = next((r for r in range(column, n) if not F.is_zero(work[r][column])), None)
        if pivot is None:
            return None
        work[column], work[pivot] = work[pivot], work[column]
        inverse = F.invert(work[column][column])
        work[column] = [F.mul(c, inverse) if not F.is_zero(c) else c for c in work[column]]
        for r in range(n):
            factor = work[r][column]
            if r == column or F.is_zero(factor):
                continue
            work[r] = [a if F.is_zero(b) else F.sub(a, F.mul(factor, b)) for a, b in zip(work[r], work[column])]
    return [row[n:] for row in work]


def _row_times(v: list[T], M: Matrix[T], F: Domain[T]) -> list[T]:
    """The row vector ``v`` times the matrix ``M``."""
    result = [F.zero] * (len(M[0]) if M else 0)
    for c, row in zip(v, M):
        if F.is_zero(c):
            continue
        for j, m in enumerate(row):
            if not F.is_zero(m):
                result[j] = F.add(result[j], F.mul(c, m))
    return result


def _charpoly(M: Matrix[T], F: Domain[T]) -> list[T]:
    """The characteristic polynomial `\\det(t I - M)` of a square matrix
    over the field ``F`` (monic, highest degree first), through the
    Hessenberg form ([Cohen]_, algorithm 2.2.9)."""
    n = len(M)
    H = [list(row) for row in M]
    for m in range(1, n - 1):
        i = next((r for r in range(m, n) if not F.is_zero(H[r][m - 1])), None)
        if i is None:
            continue
        if i != m:
            H[i], H[m] = H[m], H[i]
            for row in H:
                row[i], row[m] = row[m], row[i]
        pivot = F.invert(H[m][m - 1])
        for j in range(m + 1, n):
            if F.is_zero(H[j][m - 1]):
                continue
            u = F.mul(H[j][m - 1], pivot)
            H[j] = [a if F.is_zero(b) else F.sub(a, F.mul(u, b)) for a, b in zip(H[j], H[m])]
            for row in H:
                if not F.is_zero(row[j]):
                    row[m] = F.add(row[m], F.mul(u, row[j]))
    p: list[list[T]] = [[F.one]]
    for m in range(1, n + 1):
        current = densearith.dup_mul([F.one, F.neg(H[m - 1][m - 1])], p[m - 1], F)
        t = F.one
        for i in range(1, m):
            t = F.mul(t, H[m - i][m - i - 1])
            if F.is_zero(t):
                break
            c = F.mul(t, H[m - i - 1][m - 1])
            if not F.is_zero(c):
                current = densearith.dup_sub(current, densearith.dup_mul_ground(p[m - i - 1], c, F), F)
        p.append(current)
    return p[n]


def _low(p: list[T], size: int, F: Domain[T]) -> list[T]:
    """The coefficients of a dense polynomial lowest degree first, padded
    to ``size``."""
    result = list(reversed(p))
    return result + [F.zero] * (size - len(result))


def _high(v: list[T], F: Domain[T]) -> list[T]:
    """The dense polynomial (highest degree first) of the coefficients
    ``v`` given lowest degree first."""
    return densebasic.dup_strip(list(reversed(v)), F)


# Finite extensions of the field of the parameters

class ResidueField:
    """A finite extension `K = C[\\theta]/(m)` of the field `C` of the
    parameters, with the tower it was built by: `K` is `P(\\rho)` for a
    root `\\rho` of the irreducible ``adjoined`` over the parent field
    `P = C(\\theta_P)`, `\\theta = \\rho + s\\theta_P`; ``to_tower`` has the
    coordinates of `\\theta^l` in the tower basis `\\theta_P^i\\rho^j`
    (index `j [P : C] + i`), ``from_tower`` is its inverse. The field
    `C` itself is `C[\\theta]/(\\theta)`.

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.polys.domains.sparsefractionfield import SparseFractionField
    >>> from sympy_extras.polys.domains.sparsepolynomialring import RationalPolynomialRing
    >>> from sympy_extras.integrals.curves_parametric_logs import ResidueField
    >>> a = Symbol('a')
    >>> C = SparseFractionField(RationalPolynomialRing(['a']))
    >>> Q = ResidueField.rational(C)
    >>> K = Q.adjoin([Q.constant(C.one), [], Q.constant(C.from_expr(-a**2 - 1))])  # t**2 - (a**2 + 1)
    >>> K.degree, K.expression(K.root())
    (2, sqrt(a**2 + 1))
    """

    def __init__(self, C: SparseFractionField[Fraction], minpoly: CPoly, parent: Optional[ResidueField],
                 adjoined: Optional[KPoly], to_tower: Matrix[Constant], from_tower: Matrix[Constant]) -> None:
        self.C: Final[SparseFractionField[Fraction]] = C
        #: the minimal polynomial of the generator over `C`, monic
        self.minpoly: Final[CPoly] = minpoly
        self.K: Final[QuotientField[Constant]] = QuotientField(C, minpoly)
        self.degree: Final[int] = densebasic.dup_degree(minpoly)
        self.parent: Final[Optional[ResidueField]] = parent
        self.adjoined: Final[Optional[KPoly]] = adjoined
        self.to_tower: Final[Matrix[Constant]] = to_tower
        self.from_tower: Final[Matrix[Constant]] = from_tower
        # the expression of the root adjoined, computed when first asked
        self._root: Optional[Expr] = None
        self._root_known = False

    @classmethod
    def rational(cls, C: SparseFractionField[Fraction]) -> ResidueField:
        """The field `C` itself."""
        return cls(C, [C.one, C.zero], None, None, [], [])

    def constant(self, c: Constant) -> KElement:
        """The element ``c`` of `C` in `K`."""
        return [] if self.C.is_zero(c) else [c]

    def constant_poly(self, p: CPoly) -> KPoly:
        """A polynomial over `C` as one over `K`."""
        return [self.constant(c) for c in p]

    def _tower_vector(self, x: KElement) -> list[Constant]:
        return _row_times(_low(x, self.degree, self.C), self.to_tower, self.C)

    def _from_tower_vector(self, v: list[Constant]) -> KElement:
        return _high(_row_times(v, self.from_tower, self.C), self.C)

    def from_parent(self, x: KElement) -> KElement:
        """An element of the parent field in this one."""
        parent = self.parent
        if parent is None:
            raise ValueError("a field without parent")
        v = _low(x, parent.degree, self.C) + [self.C.zero] * (self.degree - parent.degree)
        return self._from_tower_vector(v)

    def root(self) -> KElement:
        """The root `\\rho` adjoined to the parent field."""
        parent = self.parent
        if parent is None:
            raise ValueError("a field without parent")
        v = [self.C.zero] * self.degree
        v[parent.degree] = self.C.one
        return self._from_tower_vector(v)

    def adjoin(self, g: KPoly) -> ResidueField:
        """The extension by a root of the polynomial ``g`` over this field,
        irreducible of degree at least two, by a primitive element
        `\\rho + s\\theta` (see the module docstring)."""
        K = self.K
        C = self.C
        g = densetools.dup_monic(g, K)
        k = self.degree
        d = densebasic.dup_degree(g)
        size = k * d
        if size > RESIDUE_FIELD_DEGREE:
            raise ValueError("the field of the residues is too large")
        shifts = [0] if k == 1 else [1, -1, 2, -2, 3, -3, 5, -5, 7]
        for s in shifts:
            # theta' = t + s theta_P in P[t]/(g)
            theta = densebasic.dup_strip([K.one, K.mul(K.from_int(s), K.generator) if k > 1 else K.zero], K)
            power: KPoly = [K.one]
            rows: Matrix[Constant] = []
            for _ in range(size + 1):
                rows.append(self._flatten(power, d))
                power = densearith.dup_rem(densearith.dup_mul(power, theta, K), g, K)
            V = rows[:size]
            inverse = _inverse_matrix(V, C)
            if inverse is None:
                continue
            lam = _row_times(rows[size], inverse, C)
            minpoly = densebasic.dup_strip([C.one] + [C.neg(lam[size - i]) for i in range(1, size + 1)], C)
            return ResidueField(C, minpoly, self, g, V, inverse)
        raise ValueError("no primitive element found")

    def _flatten(self, p: KPoly, d: int) -> list[Constant]:
        """The coordinates over `C` of an element `\\sum_j p_j \\rho^j` of
        the tower `K[\\rho]` (index `j [K : C] + i` for `\\theta^i \\rho^j`)."""
        result: list[Constant] = []
        for c in _low(p, d, self.K):
            result.extend(_low(c, self.degree, self.C))
        return result

    def expression(self, x: KElement) -> Optional[Expr]:
        """``x`` as an expression in the parameters (named as the field of
        the parameters names them) and radicals: through the tower,
        each step a root of a binomial or of a quadratic polynomial;
        ``None`` when a step has no such expression (or the field has no
        tower)."""
        C = self.C
        if self.degree == 1:
            return C.to_expr(x[0]) if x else Integer(0)
        parent = self.parent
        rho = self.root_expression()
        if parent is None or rho is None:
            return None
        v = self._tower_vector(x)
        k = parent.degree
        terms: list[Expr] = []
        for j in range(len(v) // k):
            b = _high(v[j * k:(j + 1) * k], C)
            if not b:
                continue
            coefficient = parent.expression(b)
            if coefficient is None:
                return None
            terms.append(coefficient if j == 0 else mul(coefficient, pow(rho, Integer(j))))
        return add(*terms) if terms else Integer(0)

    def root_expression(self) -> Optional[Expr]:
        """The expression of the root `\\rho` adjoined to the parent field
        (``None`` without one)."""
        if not self._root_known:
            parent = self.parent
            adjoined = self.adjoined
            self._root = None if parent is None or adjoined is None else parent._root_of(adjoined)
            self._root_known = True
        return self._root

    def _root_of(self, g: KPoly) -> Optional[Expr]:
        """A root of the monic polynomial ``g`` over this field in radicals
        when ``g`` is a binomial `t^q - c` or quadratic, else ``None``."""
        K = self.K
        d = densebasic.dup_degree(g)
        if all(K.is_zero(c) for c in g[1:d]):
            return self._radical(K.neg(g[d]), d)
        if d == 2:
            # t**2 + p t + q: -p/2 + sqrt(p**2/4 - q)
            half = K.mul(g[1], K.from_ground(self.C.convert(Fraction(1, 2), QQ)))
            root = self._radical(K.sub(K.mul(half, half), g[2]), 2)
            minus_half = self.expression(K.neg(half))
            if root is None or minus_half is None:
                return None
            return add(minus_half, root)
        return None

    def _radical(self, c: KElement, q: int) -> Optional[Expr]:
        """A `q`-th root of the element ``c`` of this field: `\\theta^j
        c_0^{1/q}` when `c = \\theta^{q j} c_0` with `c_0` in `C` (the
        `q`-th powers taken out of the numerator and the denominator of
        `c_0`), otherwise the `q`-th root of its expression."""
        K = self.K
        if not c:
            return Integer(0)
        if self.degree > 1:
            inverse = K.invert(K.generator)
            for j in range(self.degree):
                c0 = K.mul(c, K.pow(inverse, q * j))
                if len(c0) == 1:
                    power = self.expression(K.pow(K.generator, j))
                    if power is not None:
                        return mul(power, _constant_radical(c0[0], q, self.C))
        elif len(c) == 1:
            return _constant_radical(c[0], q, self.C)
        inner = self.expression(c)
        if inner is None:
            return None
        return pow(inner, Rational(1, q))


def _polynomial_radical(p: PolyElement[Fraction], q: int, C: SparseFractionField[Fraction]) -> Expr:
    """A `q`-th root of the polynomial ``p`` in the parameters, the `q`-th
    powers of its factors taken out (a product of `q`-th roots is a
    `q`-th root of the product)."""
    constant, factors = factor_list(C.ring.to_expr(p))
    outside: Expr = Integer(1)
    remaining: Expr = Integer(1)
    for base, k in factors:
        exponent = int(k) if isinstance(k, Integer) else 1
        if exponent >= q:
            outside = mul(outside, pow(base, Integer(exponent // q)))
        if exponent % q:
            remaining = mul(remaining, pow(base, Integer(exponent % q)))
    return mul(outside, pow(constant, Rational(1, q)), pow(remaining, Rational(1, q)))


def _constant_radical(c: Constant, q: int, C: SparseFractionField[Fraction]) -> Expr:
    """A `q`-th root of the element ``c`` of `C`: that of its numerator
    over that of its denominator."""
    return mul(_polynomial_radical(c.numer, q, C), pow(_polynomial_radical(c.denom, q, C), Integer(-1)))


def _polynomial_expr(p: CPoly, C: SparseFractionField[Fraction], t: Expr) -> Expr:
    n = len(p) - 1
    return add(*[mul(C.to_expr(c), pow(t, Integer(n - i))) for i, c in enumerate(p) if not C.is_zero(c)])


def _factor_over_parameters(f: CPoly, C: SparseFractionField[Fraction]) -> list[CPoly]:
    """The monic irreducible factors over `C` of the squarefree polynomial
    ``f``: its numerator factored over the rationals in the variable and
    the parameters (Gauss's lemma)."""
    if densebasic.dup_degree(f) <= 1:
        return [densetools.dup_monic(f, C)]
    name = 'residue_t'
    while name in C.names:
        name += '_'
    t = Dummy(name)
    numerator = fraction(cancel(_polynomial_expr(f, C, t)))[0]
    _, factors = factor_list(numerator, t, *[Symbol(n) for n in C.names])
    result: list[CPoly] = []
    for g, _ in factors:
        if t not in g.free_symbols:
            continue
        terms = dict_from_expr(g, [t.name], C)
        top = max(m[0] for m in terms)
        result.append(densetools.dup_monic([terms.get((top - i,), C.zero) for i in range(top + 1)], C))
    return result


def _is_squarefree(f: list[T], F: Domain[T]) -> bool:
    return densebasic.dup_degree(dup_gcd(f, densetools.dup_diff(f, 1, F), F)) <= 0


def _norm(field: ResidueField, g: KPoly) -> CPoly:
    """`\\operatorname{Norm}_{K/C}(g)` for a monic ``g`` over `K`: the
    characteristic polynomial of the multiplication by `t` on `K[t]/(g)`."""
    K = field.K
    C = field.C
    d = densebasic.dup_degree(g)
    k = field.degree
    rows: Matrix[Constant] = []
    for j in range(d):
        for i in range(k):
            # theta^i t^j times t
            theta_i = densebasic.dup_strip([C.one] + [C.zero] * i, C)
            element: KPoly = [K.reduce(theta_i)] + [K.zero] * (j + 1)
            rows.append(field._flatten(densearith.dup_rem(element, g, K), d))
    return _charpoly(rows, C)


def _factor_over(field: ResidueField, f: KPoly) -> list[KPoly]:
    """The monic irreducible factors over `K` of the monic squarefree
    ``f`` (Trager's factorisation by norms)."""
    K = field.K
    C = field.C
    if densebasic.dup_degree(f) <= 1:
        return [f]
    if field.degree == 1:
        constants = [c[0] if c else C.zero for c in f]
        return [field.constant_poly(q) for q in _factor_over_parameters(constants, C)]
    for s in [0, 1, -1, 2, -2, 3, -3]:
        shift = K.mul(K.from_int(s), K.generator)
        shifted = densetools.dup_shift(f, K.neg(shift), K)
        norm = _norm(field, shifted)
        if not _is_squarefree(norm, C):
            continue
        factors: list[KPoly] = []
        for q in _factor_over_parameters(norm, C):
            g = dup_gcd(shifted, field.constant_poly(q), K)
            if densebasic.dup_degree(g) >= 1:
                factors.append(densetools.dup_monic(densetools.dup_shift(g, shift, K), K))
        return factors
    raise ValueError("no squarefree norm found")


def splitting_field(R: CPoly, C: SparseFractionField[Fraction]) -> tuple[ResidueField, list[KElement]]:
    """The splitting field over `C` of the squarefree polynomial ``R`` and
    its roots there; ``ValueError`` beyond :data:`RESIDUE_FIELD_DEGREE`."""
    field = ResidueField.rational(C)
    pending: list[KPoly] = [field.constant_poly(R)]
    roots: list[KElement] = []
    while pending:
        nonlinear: list[KPoly] = []
        for g in pending:
            for factor in _factor_over(field, g):
                if densebasic.dup_degree(factor) == 1:
                    roots.append(field.K.neg(factor[1]))
                elif densebasic.dup_degree(factor) > 1:
                    nonlinear.append(factor)
        if not nonlinear:
            break
        first = nonlinear[0]
        bigger = field.adjoin(first)
        rho = bigger.root()
        roots = [bigger.from_parent(r) for r in roots] + [rho]
        lifted = [[bigger.from_parent(c) for c in g] for g in nonlinear]
        # the adjoined factor without the root found
        quotient, _ = densearith.dup_div(lifted[0], [bigger.K.one, bigger.K.neg(rho)], bigger.K)
        pending = [quotient] + lifted[1:]
        field = bigger
    return field, roots


# The algebra O/D^r O at the regular poles

class _Algebra(Generic[T]):
    """`O/M O` for the ring `O = \\bigoplus_i F[z] w_i` of the integral
    elements, `w_i w_j = \\sum_k m_{ijk} w_k` (``table[i][j]`` the
    polynomials `m_{ijk}`): elements as the lists of their `n`
    coordinates, polynomials in `z` reduced modulo `M`."""

    def __init__(self, F: Domain[T], modulus: list[T], table: list[list[list[list[T]]]], unit: list[list[T]]
                 ) -> None:
        R: PolynomialRing[T] = PolynomialRing(F, 'z')
        self.F: Final[Domain[T]] = F
        self.R: Final[PolynomialRing[T]] = R
        self.modulus: Final[list[T]] = modulus
        self.n: Final[int] = len(unit)
        self.table: Final[list[list[list[list[T]]]]] = [[[R.rem(c, modulus) for c in entry] for entry in row]
                                                        for row in table]
        self.unit: Final[list[list[T]]] = [R.rem(c, modulus) for c in unit]
        self.size: Final[int] = densebasic.dup_degree(modulus)

    def reduced(self, a: list[list[T]]) -> list[list[T]]:
        return [self.R.rem(c, self.modulus) for c in a]

    def one(self) -> list[list[T]]:
        return list(self.unit)

    def constant(self, c: T) -> list[list[T]]:
        return self.scaled(self.unit, c)

    def add(self, a: list[list[T]], b: list[list[T]]) -> list[list[T]]:
        return [self.R.add(u, v) for u, v in zip(a, b)]

    def sub(self, a: list[list[T]], b: list[list[T]]) -> list[list[T]]:
        return [self.R.sub(u, v) for u, v in zip(a, b)]

    def scaled(self, a: list[list[T]], c: T) -> list[list[T]]:
        return [densearith.dup_mul_ground(u, c, self.F) for u in a]

    def mul(self, a: list[list[T]], b: list[list[T]]) -> list[list[T]]:
        R = self.R
        M = self.modulus
        result: list[list[T]] = [R.zero] * self.n
        for i, u in enumerate(a):
            if not u:
                continue
            for j, v in enumerate(b):
                if not v:
                    continue
                product = R.rem(R.mul(u, v), M)
                if not product:
                    continue
                for k, m in enumerate(self.table[i][j]):
                    if m:
                        result[k] = R.add(result[k], R.mul(product, m))
        return [R.rem(c, M) for c in result]

    def times_z(self, a: list[list[T]]) -> list[list[T]]:
        R = self.R
        return [R.rem(R.mul(c, [self.F.one, self.F.zero]), self.modulus) if c else c for c in a]

    def flatten(self, a: list[list[T]]) -> list[T]:
        """The coordinates over `F` in the basis `z^j w_i` (index `i
        \\deg M + j`)."""
        result: list[T] = []
        for c in a:
            result.extend(_low(c, self.size, self.F))
        return result


def _lift(p: list[T], F: Domain[T]) -> list[list[T]]:
    """A polynomial over `F` as one over an extension `F[\\theta]/(m)`."""
    return [[c] if not F.is_zero(c) else [] for c in p]


# The data of the logarithmic part

class _Setup(Generic[T]):
    """The pole orders at infinity of the basis, its table of
    multiplication (``table[i][j]`` the coordinates of `w_i w_j`,
    polynomials), the coordinates of `1`, the unramified part ``D`` of the
    denominator and the coordinates of `\\alpha = A/D' \\bmod D` in `B = O/D
    O`, whose eigenvalues are the residues, over the field of constants
    `F` (that of the parameters, the rationals at a specialisation, or a
    prime field for its reduction)."""

    def __init__(self, F: Domain[T], orders: list[int], D: list[T], alpha: list[list[T]],
                 table: list[list[list[list[T]]]], unit: list[list[T]]) -> None:
        self.F: Final[Domain[T]] = F
        self.R: Final[PolynomialRing[T]] = PolynomialRing(F, 'z')
        self.orders: Final[list[int]] = orders
        self.D: Final[list[T]] = D
        self.alpha: Final[list[list[T]]] = alpha
        self.table: Final[list[list[list[list[T]]]]] = table
        self.unit: Final[list[list[T]]] = unit
        self._powers: dict[int, list[T]] = {}

    def D_power(self, r: int) -> list[T]:
        found = self._powers.get(r)
        if found is None:
            found = self.R.pow(self.D, r)
            self._powers[r] = found
        return found


def _setup_on(E: FunctionField[T], basis: list[Element[T]], orders: list[int], D: list[T], alpha: list[list[T]]
              ) -> _Setup[T]:
    """The :class:`_Setup` of the integral ``basis`` of ``E``."""
    n = len(basis)
    table: list[list[list[list[T]]]] = [[[] for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            table[i][j] = table[j][i] = _polynomial_coordinates(E, basis[i] * basis[j], basis)
    return _Setup(E.K, orders, D, alpha, table, _polynomial_coordinates(E, E.one(), basis))


def _polynomial_coordinates(E: FunctionField[T], e: Element[T], basis: list[Element[T]]) -> list[list[T]]:
    """The coordinates of the integral element ``e`` in the integral
    ``basis``, polynomials."""
    result: list[list[T]] = []
    for c in E.coordinates(e, basis):
        if c.numer and densebasic.dup_degree(c.denom) > 0:
            raise ValueError("an element which is not integral")
        result.append(densearith.dup_mul_ground(c.numer, E.K.invert(c.denom[0]), E.K) if c.numer else [])
    return result


class _Divisors(Generic[T, V]):
    """The classes of places of the same residue over the extension `K`
    of the field of constants `F` (``residues`` the distinct eigenvalues
    of `\\alpha`, all in `K`; ``embed`` the inclusion of the polynomials
    over `F` into those over `K`), their idempotents in `O/D^r O \\otimes
    K`, and the search of a function with a given divisor."""

    def __init__(self, setup: _Setup[T], K: Domain[V], embed: Callable[[list[T]], list[V]], residues: list[V]
                 ) -> None:
        self.setup: Final[_Setup[T]] = setup
        self.K: Final[Domain[V]] = K
        self.embed: Final[Callable[[list[T]], list[V]]] = embed
        self.residues: Final[list[V]] = residues
        self._algebras: dict[int, _Algebra[V]] = {}
        self._idempotents: dict[tuple[int, int], list[list[V]]] = {}
        self._columns: dict[tuple[int, int], list[list[list[V]]]] = {}

    def algebra(self, r: int) -> _Algebra[V]:
        """`O/D^r O \\otimes K`."""
        found = self._algebras.get(r)
        if found is None:
            setup = self.setup
            embed = self.embed
            table = [[[embed(c) for c in entry] for entry in row] for row in setup.table]
            found = _Algebra(self.K, embed(setup.D_power(r)), table, [embed(c) for c in setup.unit])
            self._algebras[r] = found
        return found

    def idempotent(self, index: int, r: int) -> list[list[V]]:
        """The idempotent of the places whose residue is
        ``residues[index]`` modulo `D^r`: Lagrange's interpolation of the
        eigenvalues of `\\alpha` modulo `D`, then Newton's iteration `e
        \\leftarrow 3e^2 - 2e^3` (the precision doubles)."""
        found = self._idempotents.get((index, r))
        if found is not None:
            return found
        K = self.K
        precision = max((p for i, p in self._idempotents if i == index and p <= r), default=0)
        if precision:
            e = self._idempotents[(index, precision)]
        else:
            B = self.algebra(1)
            alpha = [self.embed(a) for a in self.setup.alpha]
            rho = self.residues[index]
            e = B.one()
            for j, sigma in enumerate(self.residues):
                if j == index:
                    continue
                factor = B.sub(alpha, B.constant(sigma))
                e = B.scaled(B.mul(e, factor), K.invert(K.sub(rho, sigma)))
            precision = 1
            self._idempotents[(index, 1)] = e
        while precision < r:
            precision = min(2 * precision, r)
            B_p = self.algebra(precision)
            e = B_p.reduced(e)
            square = B_p.mul(e, e)
            cube = B_p.mul(square, e)
            e = B_p.sub(B_p.scaled(square, K.from_int(3)), B_p.scaled(cube, K.from_int(2)))
            self._idempotents[(index, precision)] = e
        return e

    def columns(self, index: int, r: int) -> list[list[list[V]]]:
        """The products `w_i e` modulo `D^r` of the basis elements and the
        idempotent of the class ``index``."""
        found = self._columns.get((index, r))
        if found is None:
            e = self.idempotent(index, r)
            B = self.algebra(r)
            K = self.K
            n = len(self.setup.unit)
            found = [B.mul([[K.one] if j == i else [] for j in range(n)], e) for i in range(n)]
            self._columns[(index, r)] = found
        return found

    def principal_multiple(self, coefficients: list[int], n: int) -> Optional[tuple[list[list[V]], int]]:
        """``(N, k)`` with `u = \\sum_i N_i w_i/D^k` of divisor `n
        \\sum_\\rho c_\\rho [\\rho]` (``coefficients`` the `c_\\rho`, in the
        order of the residues), or ``None`` when that divisor is not
        principal."""
        setup = self.setup
        K = self.K
        d = densebasic.dup_degree(setup.D)
        k = max([0] + [-n * c for c in coefficients])
        degree_den = k * d
        unknowns: list[tuple[int, int]] = []
        for i, order in enumerate(setup.orders):
            for s in range(degree_den - order + 1):
                unknowns.append((i, s))
        if not unknowns:
            return None
        # the equations class by class, eliminated as they come: no
        # solution as soon as the rank is the number of unknowns
        pivots: dict[int, dict[int, V]] = {}
        for index, c in sorted(enumerate(coefficients), key=lambda item: -abs(item[1])):
            r = n * c + k
            if r <= 0:
                continue
            B = self.algebra(r)
            columns: list[list[V]] = []
            for i, v in enumerate(self.columns(index, r)):
                for s in range(degree_den - setup.orders[i] + 1):
                    columns.append(B.flatten(v))
                    v = B.times_z(v)
            for p in range(len(columns[0])):
                row = {u: column[p] for u, column in enumerate(columns) if not K.is_zero(column[p])}
                if not row:
                    continue
                reduced = K.sparse_reduce([row], pivots)
                if not reduced:
                    continue
                lead = min(reduced[0])
                inverse = K.invert(reduced[0][lead])
                pivots[lead] = {u: K.mul(value, inverse) for u, value in reduced[0].items()}
                if len(pivots) == len(unknowns):
                    return None
        echelon = K.sparse_echelon(list(pivots.values()))
        kernel = K.nullspace([[row.get(u, K.zero) for u in range(len(unknowns))] for row in echelon], len(unknowns))
        solution = kernel[0]
        N: list[list[V]] = []
        for i, order in enumerate(setup.orders):
            top = degree_den - order
            coefficients_i = [K.zero] * max(top + 1, 0)
            for u, (j, s) in enumerate(unknowns):
                if j == i:
                    coefficients_i[top - s] = solution[u]
            N.append(densebasic.dup_strip(coefficients_i, K))
        return N, k


# The rational structure of the residues

def _rational_vectors(values: list[KElement], field: ResidueField) -> list[list[Fraction]]:
    """Vectors over the rationals with the same linear relations over the
    rationals as the elements ``values`` of `K`: their coordinates over
    `C`, each over a common denominator, coefficient by coefficient in
    the parameters."""
    C = field.C
    ring = C.ring
    columns: list[list[dict[tuple[int, ...], Fraction]]] = [[] for _ in values]
    for i in range(field.degree):
        coordinates = [_low(v, field.degree, C)[i] for v in values]
        common = ring.one
        for c in coordinates:
            if c.numer.terms:
                common = ring.lcm(common, c.denom)
        for j, c in enumerate(coordinates):
            if not c.numer.terms:
                columns[j].append({})
                continue
            columns[j].append(dict((c.numer * ring.exquo(common, c.denom)).terms))
    keys: list[tuple[int, tuple[int, ...]]] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for column in columns:
        for i, terms in enumerate(column):
            for m in terms:
                if (i, m) not in seen:
                    seen.add((i, m))
                    keys.append((i, m))
    return [[Fraction(column[i].get(m, Fraction(0))) for i, m in keys] for column in columns]


def _rank(vectors: list[list[Fraction]]) -> int:
    return len(QQ.sparse_echelon([{j: c for j, c in enumerate(v) if c} for v in vectors]))


def _rational_basis(vectors: list[list[Fraction]]) -> tuple[list[int], list[list[Fraction]]]:
    """The indices of a basis of the span of ``vectors`` over the
    rationals and the coordinates of every vector in it."""
    chosen: list[int] = []
    for i, vector in enumerate(vectors):
        if _rank([vectors[j] for j in chosen] + [vector]) > len(chosen):
            chosen.append(i)
    r = len(chosen)
    dimension = len(vectors[0]) if vectors else 0
    coordinates: list[list[Fraction]] = []
    for vector in vectors:
        rows: list[dict[int, Fraction]] = []
        for k in range(dimension):
            row = {j: vectors[chosen[j]][k] for j in range(r) if vectors[chosen[j]][k]}
            if vector[k]:
                row[r] = vector[k]
            if row:
                rows.append(row)
        solution = [Fraction(0)] * r
        for row in QQ.sparse_echelon(rows):
            pivot = min(row)
            if pivot == r:
                raise ValueError("a residue outside the span of the basis")
            solution[pivot] = row.get(r, Fraction(0))
        coordinates.append(solution)
    return chosen, coordinates


# The result

class LogarithmicTerm:
    """`c \\log u` with `c` in `K` and `u = \\sum_i N_i w_i/D^k`, ``u`` the
    element of the function field over `K`."""

    def __init__(self, coefficient: KElement, u: Element[KElement]) -> None:
        self.coefficient: Final[KElement] = coefficient
        self.u: Final[Element[KElement]] = u


class LogarithmicPart:
    """The verdict of the logarithmic part: ``nonelementary`` ``False``
    with the logarithms when they account for the whole integrand,
    ``True`` when the integral is proved not elementary for generic
    parameters (``reason``: ``'not torsion'``, ``'first kind'``), ``None``
    when undecided (``reason`` says why)."""

    def __init__(self, nonelementary: Optional[bool], reason: str, field: Optional[ResidueField],
                 terms: list[LogarithmicTerm]) -> None:
        self.nonelementary: Final[Optional[bool]] = nonelementary
        self.reason: Final[str] = reason
        self.field: Final[Optional[ResidueField]] = field
        self.terms: Final[list[LogarithmicTerm]] = terms


def _undecided(reason: str) -> LogarithmicPart:
    return LogarithmicPart(None, reason, None, [])


def _lifted_fraction(c: FracElement[T], F: Domain[T]) -> FracElement[list[T]]:
    return FracElement(_lift(c.numer, F), _lift(c.denom, F))


def _lifted_element(e: Element[T], E_K: FunctionField[list[T]], F: Domain[T]) -> Element[list[T]]:
    return Element(E_K, [_lifted_fraction(c, F) for c in e.coefficients])


def _basis_discriminant(E: FunctionField[T], basis: list[Element[T]]) -> list[T]:
    """The discriminant `\\det(\\operatorname{Tr}(w_i w_j))` of the
    integral basis, a polynomial whose roots are the branch points."""
    d = E.discriminant(basis)
    if densebasic.dup_degree(d.denom) > 0:
        raise ValueError("a basis which is not integral")
    return d.numer


def _vanishes_at_all_places(E: FunctionField[Constant], basis: list[Element[Constant]], A: list[CPoly],
                            D: CPoly) -> bool:
    """Whether `\\sum_i A_i w_i` vanishes at every place above the roots
    of ``D`` (squarefree): its `n`-th power is in `D \\mathcal{O}`."""
    R = E.R
    Kx = E.Kx
    element = E.zero()
    for a, w in zip(A, basis):
        if a:
            element = element + w.scaled(Kx.from_ring(a))
    for c in E.coordinates(element.power(E.n), basis):
        if not c.numer:
            continue
        if densebasic.dup_degree(c.denom) > 0 or R.rem(c.numer, D):
            return False
    return True


def _alpha(E: FunctionField[Constant], A: list[CPoly], D: CPoly, D0: CPoly) -> list[CPoly]:
    """The coordinates of `\\alpha = A/D' \\bmod D_0` in the basis."""
    R = E.R
    inverse = dup_invert(R.rem(R.diff(D), D0), D0, E.K)
    return [R.rem(R.mul(a, inverse), D0) for a in A]


def _residue_polynomial(setup: _Setup[Constant]) -> CPoly:
    """The squarefree part of the characteristic polynomial of the
    multiplication by `\\alpha` on `B`: the residues are its roots."""
    C = setup.F
    n = len(setup.unit)
    B: _Algebra[Constant] = _Algebra(C, setup.D, setup.table, setup.unit)
    d = densebasic.dup_degree(setup.D)
    rows: Matrix[Constant] = []
    for i in range(n):
        for j in range(d):
            unit: list[CPoly] = [[] for _ in range(n)]
            unit[i] = [C.one] + [C.zero] * j
            rows.append(B.flatten(B.mul(setup.alpha, unit)))
    return dup_sqf_part(_charpoly(rows, C), C)


def logarithmic_part(E: FunctionField[Constant], basis: list[Element[Constant]], orders: list[int],
                     A: list[CPoly], D: CPoly, h: Element[Constant], curve_x: list[CPoly]) -> LogarithmicPart:
    """The logarithmic part of `\\int h\\,dz`, `h = \\sum_i A_i w_i/D` the
    reduced integrand on the curve ``E`` over the field of the parameters
    (``basis`` integral and normal at infinity with the pole ``orders``,
    `h z^2` integral at infinity, `D` monic squarefree; ``curve_x`` the
    curve in the original variable, for the reduction modulo primes); see
    the module docstring."""
    C = E.K
    if not isinstance(C, SparseFractionField):
        raise TypeError("the field of the parameters expected")
    R = E.R
    genus = genus_of_orders(orders)
    if genus is None:
        return _undecided('constants')
    # the places above the roots of the discriminant of the integral basis
    # are those which ramify
    bad = R.gcd(D, _basis_discriminant(E, basis))
    if densebasic.dup_degree(bad) > 0 and not _vanishes_at_all_places(E, basis, A, bad):
        # a residue at a ramified place
        return _undecided('ramified poles')
    D0 = R.exquo(D, bad)
    if densebasic.dup_degree(D0) < 1:
        return LogarithmicPart(True, 'first kind', None, [])
    setup: _Setup[Constant] = _setup_on(E, basis, orders, D0, _alpha(E, A, D, D0))
    try:
        field, residues = splitting_field(_residue_polynomial(setup), C)
    except ValueError:
        return _undecided('field of the residues')
    K = field.K
    nonzero = [i for i, rho in enumerate(residues) if not K.is_zero(rho)]
    if not nonzero:
        return LogarithmicPart(True, 'first kind', field, [])
    chosen, coordinates = _rational_basis(_rational_vectors([residues[i] for i in nonzero], field))
    divisors: list[tuple[KElement, int, list[int]]] = []
    for j, index in enumerate(chosen):
        fractions_ = [Fraction(0)] * len(residues)
        for position, i in enumerate(nonzero):
            fractions_[i] = coordinates[position][j]
        m = 1
        for q in fractions_:
            m = lcm(m, q.denominator)
        divisors.append((residues[nonzero[index]], m, [int(q * m) for q in fractions_]))
    generic: _Divisors[Constant, KElement] = _Divisors(setup, K, lambda p: _lift(p, C), residues)
    special: Optional[_Special] = None
    if genus > 0:
        special = _good_specialisation(E, basis, setup, field, residues, curve_x, genus)
    E_K: FunctionField[KElement] = FunctionField([_lift(c, C) for c in E.curve], E.x, E.y, K)
    Kz = E_K.Kx
    # the multiples n tried: 1 on a curve of genus zero (every divisor of
    # degree zero is principal there); otherwise those not excluded at a
    # good specialisation (see _Special); the first of every divisor
    # before the linear algebra over K, the slow part
    firsts: list[int] = []
    for beta, m, c in divisors:
        first = 1 if special is None else special.candidate(c, 0)
        if first is None:
            if special is not None and special.bound is not None:
                # no multiple of delta(a_0) dividing the bound on the
                # torsion is principal: delta(a_0) is not torsion, nor is
                # delta
                return LogarithmicPart(True, 'not torsion', field, [])
            return _undecided('torsion')
        firsts.append(first)
    terms: list[LogarithmicTerm] = []
    for (beta, m, c), first in zip(divisors, firsts):
        found: Optional[tuple[list[KPoly], int]] = None
        order: Optional[int] = first
        while order is not None:
            found = generic.principal_multiple(c, order)
            if found is not None:
                break
            if special is None:
                if genus == 0:
                    raise ValueError("a divisor of degree zero not principal on a curve of genus zero")
                return _undecided('torsion')
            if special.principal(c, order):
                # n delta(a_0) principal: were delta torsion, its order would
                # be that of delta(a_0) (the reduction is injective on the
                # torsion), a divisor of n, and n delta principal
                return LogarithmicPart(True, 'not torsion', field, [])
            order = special.candidate(c, order)
        if found is None or order is None:
            if special is not None and special.bound is not None:
                # no multiple of delta(a_0) dividing the bound is principal
                return LogarithmicPart(True, 'not torsion', field, [])
            return _undecided('torsion')
        N, k = found
        u = E_K.zero()
        for N_i, w in zip(N, basis):
            if N_i:
                u = u + _lifted_element(w, E_K, C).scaled(Kz.from_ring(N_i))
        u = u.scaled(Kz.invert(Kz.from_ring(_lift(setup.D_power(k), C))))
        coefficient = K.mul(beta, K.from_ground(C.convert(Fraction(1, order * m), QQ)))
        terms.append(LogarithmicTerm(coefficient, u))
    # the exact check: h - sum c u'/u
    rest = _lifted_element(h, E_K, C)
    for term in terms:
        rest = rest - (term.u.derivative() * term.u.inverse()).scaled(Kz.from_ring([term.coefficient]))
    if rest.is_zero():
        return LogarithmicPart(False, 'elementary', field, terms)
    return LogarithmicPart(True, 'first kind', field, terms)


# The torsion at a specialisation of the parameters

def _value(p: PolyElement[Fraction], point: list[Fraction]) -> Fraction:
    total = Fraction(0)
    for monomial, c in p.terms.items():
        term = Fraction(c)
        for e, v in zip(monomial, point):
            term *= v ** e
        total += term
    return total


def _specialised(c: Constant, point: list[Fraction]) -> Optional[Fraction]:
    denominator = _value(c.denom, point)
    if not denominator:
        return None
    return _value(c.numer, point) / denominator


def _specialised_poly(p: CPoly, point: list[Fraction]) -> Optional[list[Fraction]]:
    values: list[Fraction] = []
    for c in p:
        v = _specialised(c, point)
        if v is None:
            return None
        values.append(v)
    return densebasic.dup_strip(values, QQ)


def _total_degree(curve: list[list[T]]) -> int:
    n = len(curve) - 1
    return max(densebasic.dup_degree(c) + n - i for i, c in enumerate(curve) if c)


def _points(k: int) -> list[list[Fraction]]:
    if k == 1:
        return [[Fraction(v)] for v in _VALUES[:SPECIALISATIONS]]
    rng = random.Random(k)
    return [[Fraction(rng.choice(_VALUES)) for _ in range(k)] for _ in range(SPECIALISATIONS)]


def _divisors_of(bound: int) -> list[int]:
    divisors = [1]
    for prime, exponent in factorint(bound).items():
        divisors = [d * prime**e for d in divisors for e in range(exponent + 1)]
    return sorted(divisors)


#: the primes tried for the reduction of a specialisation (each must have
#: a root of the minimal polynomial of the number field)
_PRIMES_FROM: Final = 2**30
_PRIMES_TRIED: Final = 40


class _Special:
    """A good specialisation `a_0` of the parameters (see the module
    docstring): the classes of places over the number field `K_0 =
    \\mathbb{Q}[t]/(\\varphi)` of a place of `K` above `a_0`, the bound on
    the torsion of the Jacobian over `K_0` (``None`` without one), and the
    reduction of the whole linear algebra modulo a prime `p` at a root of
    `\\varphi` modulo `p` (``None`` without one). The reduction of a matrix
    has a rank at most that of the matrix: a multiple without a principal
    function modulo `p` has none over `K_0`."""

    def __init__(self, setup0: _Setup[Fraction], phi: list[Fraction], residues0: list[list[Fraction]],
                 bound: Optional[int], modular: Optional[_Divisors[int, int]]) -> None:
        self.setup0: Final[_Setup[Fraction]] = setup0
        self.phi: Final[list[Fraction]] = phi
        self.residues0: Final[list[list[Fraction]]] = residues0
        self.bound: Final[Optional[int]] = bound
        self.modular: Final[Optional[_Divisors[int, int]]] = modular
        self._exact: Optional[_Divisors[Fraction, list[Fraction]]] = None

    def multiples(self) -> list[int]:
        """The multiples `n` tried: the divisors of the bound, or all `n`
        up to :data:`TORSION_BOUND` without one."""
        return _divisors_of(self.bound) if self.bound is not None else list(range(1, TORSION_BOUND + 1))

    def candidate(self, coefficients: list[int], after: int) -> Optional[int]:
        """The first multiple `n > after` of the divisor `\\delta(a_0) =
        \\sum_\\rho c_\\rho [\\rho(a_0)]` which may be principal (not
        excluded modulo `p`), ``None`` when none is."""
        modular = self.modular
        for n in self.multiples():
            if n <= after:
                continue
            if modular is None or modular.principal_multiple(coefficients, n) is not None:
                return n
        return None

    def principal(self, coefficients: list[int], n: int) -> bool:
        """Whether `n \\delta(a_0)` is principal (over `K_0`)."""
        if self._exact is None:
            self._exact = _Divisors(self.setup0, QuotientField(QQ, self.phi), lambda p: _lift(p, QQ),
                                    self.residues0)
        return self._exact.principal_multiple(coefficients, n) is not None


def _good_specialisation(E: FunctionField[Constant], basis: list[Element[Constant]], setup: _Setup[Constant],
                         field: ResidueField, residues: list[KElement], curve_x: list[CPoly], genus: int
                         ) -> Optional[_Special]:
    """The first good specialisation of the parameters among
    :data:`SPECIALISATIONS` points, ``None`` when none is."""
    Kz = E.Kx
    # alpha as a function on the curve (integral), to be specialised and
    # written in the integral basis at the point
    alpha = E.zero()
    for a, w in zip(setup.alpha, basis):
        if a:
            alpha = alpha + w.scaled(Kz.from_ring(a))
    generic_degree = _total_degree(E.curve)
    for point in _points(len(field.C.names)):
        try:
            special = _specialisation(E, setup, alpha, field, residues, curve_x, genus, generic_degree, point)
        except (ValueError, ZeroDivisionError, ArithmeticError):
            special = None
        if special is not None:
            return special
    return None


def _specialised_fraction(c: FracElement[Constant], point: list[Fraction]) -> Optional[FracElement[Fraction]]:
    numerator = _specialised_poly(c.numer, point)
    denominator = _specialised_poly(c.denom, point)
    if numerator is None or denominator is None or not denominator:
        return None
    return FracElement(numerator, denominator)


def _specialisation(E: FunctionField[Constant], setup: _Setup[Constant], alpha: Element[Constant],
                    field: ResidueField, residues: list[KElement], curve_x: list[CPoly], genus: int,
                    generic_degree: int, point: list[Fraction]) -> Optional[_Special]:
    """The data of the logarithmic part at ``point`` when it is a good
    specialisation, ``None`` otherwise."""
    curve0: list[list[Fraction]] = []
    for coefficient in E.curve:
        v = _specialised_poly(coefficient, point)
        if v is None:
            return None
        curve0.append(v)
    if not curve0[0] or _total_degree(curve0) != generic_degree:
        return None
    D0 = _specialised_poly(setup.D, point)
    minpoly0 = _specialised_poly(field.minpoly, point)
    if D0 is None or minpoly0 is None:
        return None
    if densebasic.dup_degree(D0) != densebasic.dup_degree(setup.D) or not _is_squarefree(D0, QQ):
        return None
    if not _is_squarefree(minpoly0, QQ):
        return None
    E0: FunctionField[Fraction] = FunctionField(curve0, E.x, E.y, QQ)
    if not E0.unit or densebasic.dup_degree(E0.unit) != densebasic.dup_degree(E.unit):
        return None
    basis0 = E0.normal_basis()
    orders0 = E0.pole_orders_at_infinity(basis0)
    # the same genus, and the curve still absolutely irreducible (its
    # functions without poles the constants)
    if genus_of_orders(orders0) != genus:
        return None
    R0 = E0.R
    # the places above the roots of D stay unramified
    if densebasic.dup_degree(R0.gcd(D0, _basis_discriminant(E0, basis0))) > 0:
        return None
    coefficients0: list[FracElement[Fraction]] = []
    for fraction_ in alpha.coefficients:
        if not fraction_.numer:
            coefficients0.append(E0.Kx.zero)
            continue
        v0 = _specialised_fraction(fraction_, point)
        if v0 is None:
            return None
        coefficients0.append(E0.Kx.new(v0.numer, v0.denom))
    alpha0: list[list[Fraction]] = []
    for c in E0.coordinates(Element(E0, coefficients0), basis0):
        if not c.numer:
            alpha0.append([])
            continue
        if densebasic.dup_degree(R0.gcd(c.denom, D0)) > 0:
            return None
        inverse = dup_invert(R0.rem(c.denom, D0), D0, QQ) if densebasic.dup_degree(c.denom) > 0 else \
            [QQ.invert(c.denom[0])]
        alpha0.append(R0.rem(R0.mul(c.numer, inverse), D0))
    # a place of K above the point: an irreducible factor of the minimal
    # polynomial there
    _, factors = QQ.factor_dense(minpoly0)
    phi = densetools.dup_monic(min((f for f, _ in factors), key=len), QQ)
    K0: QuotientField[Fraction] = QuotientField(QQ, phi)
    residues0: list[list[Fraction]] = []
    for rho in residues:
        values = _specialised_poly(rho, point)
        if values is None:
            return None
        reduced = K0.reduce(values)
        if reduced in residues0:
            return None
        residues0.append(reduced)
    x_curve: list[list[Fraction]] = []
    for coefficient in curve_x:
        v = _specialised_poly(coefficient, point)
        if v is None:
            return None
        x_curve.append(v)
    bound = torsion_bound(x_curve, genus, phi if len(phi) > 2 else None)
    setup0 = _setup_on(E0, basis0, orders0, D0, alpha0)
    return _Special(setup0, phi, residues0, bound, _modular_divisors(setup0, phi, residues0))


def _identity(p: list[int]) -> list[int]:
    return p


def _mod(c: Fraction, Fp: FiniteField) -> int:
    """The rational ``c`` modulo the prime (``ValueError`` when it divides
    its denominator)."""
    p = Fp.p
    if c.denominator % p == 0:
        raise ValueError("not integral at the prime")
    return Fp.mul(c.numerator % p, Fp.invert(c.denominator % p))


def _mod_poly(f: list[Fraction], Fp: FiniteField) -> list[int]:
    return densebasic.dup_strip([_mod(c, Fp) for c in f], Fp)


def _modular_divisors(setup0: _Setup[Fraction], phi: list[Fraction], residues0: list[list[Fraction]]
                      ) -> Optional[_Divisors[int, int]]:
    """The reduction of the linear algebra over `K_0 = \\mathbb{Q}[t]/(\\varphi)`
    at a prime `p` and a root `r` of `\\varphi` modulo `p`: the data are
    integral at `p` and the residues stay distinct, so that every
    quantity computed (the idempotents, their products, the equations) is
    the image of the one over `K_0` under the ring homomorphism `t
    \\mapsto r` (``None`` when no prime among :data:`_PRIMES_TRIED` does)."""
    p = _PRIMES_FROM
    for _ in range(_PRIMES_TRIED):
        p = nextprime(p)
        try:
            Fp = FiniteField(p)
            _, factors = gf_factor_sqf(_mod_poly(phi, Fp), Fp)
            linear = [f for f in factors if len(f) == 2]
            if not linear:
                continue
            r = Fp.neg(linear[0][1])
            residues: list[int] = []
            for rho in residues0:
                value = 0
                for c in rho:
                    value = Fp.add(Fp.mul(value, r), _mod(c, Fp))
                if value in residues:
                    raise ValueError("residues equal modulo the prime")
                residues.append(value)
            table = [[[_mod_poly(c, Fp) for c in entry] for entry in row] for row in setup0.table]
            unit = [_mod_poly(c, Fp) for c in setup0.unit]
            alpha = [_mod_poly(c, Fp) for c in setup0.alpha]
            D = _mod_poly(setup0.D, Fp)
        except ValueError:
            continue
        setup: _Setup[int] = _Setup(Fp, setup0.orders, D, alpha, table, unit)
        return _Divisors(setup, Fp, _identity, residues)
    return None
