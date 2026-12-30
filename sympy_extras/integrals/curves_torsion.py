r"""The torsion of the Jacobian of a plane curve, bounded by reduction
modulo primes: the test which decides Trager's logarithmic part.

After the Hermite reduction, the integral of an algebraic function `h`
with simple poles is elementary exactly when every divisor `\delta_j`
built from the residues of `h` (one for each element of a basis of
their span over the rationals) is a *torsion* point of the Jacobian:
some multiple `n \delta_j` is the divisor of a function [Trager]_,
[Bronstein]_. Searching `n = 1, 2, \ldots` decides nothing when no
multiple is found, unless the search is bounded by the order of the
torsion. This module computes such a bound for a curve `C` defined over
the rationals and divisors defined over a number field `K`, by the
reduction of `C` modulo primes [Trager]_ (chapter 6):

1. **Good primes.** A prime `p` is good when it is larger than the
   degree `n` of the curve in `y` (so that the trace radical of the
   integral basis computation is the nilradical), when the reduction of
   the equation of `C` is still of degree `n` in `y` and squarefree, when
   the field of constants of the reduction is `\mathbb{F}_p` (the integral
   basis normal at infinity has one element regular everywhere) and its
   genus is the genus `g` of `C`, and when `K` has a prime `\mathfrak{p}`
   of degree one above `p` (the minimal polynomial of the generator of
   `K` has a simple root modulo `p`). The geometric genus of the special
   fibre of a model of `C` is at most `g`, its arithmetic genus being `g`:
   when it is `g`, the special fibre of the normalised model is a smooth
   curve, so `C` (and its Jacobian `J`) has good reduction at `p`.
2. **Injectivity.** For a prime of good reduction, the reduction map
   `J(K) \to J_p(\mathbb{F}_p)` is injective on the torsion of order
   prime to `p` [Katz]_ (the `\ell`-torsion is a finite étale group scheme
   over the local ring for `\ell \ne p`). So the order `n` of a torsion
   divisor class satisfies `v_\ell(n) \le v_\ell(\#J_p(\mathbb{F}_p))` for
   every prime `\ell \ne p`, and two good primes bound it:
   `n` divides `B = \prod_\ell \ell^{e_\ell}` with `e_\ell` the least
   `v_\ell(\#J_{p_i}(\mathbb{F}_{p_i}))` over the good primes `p_i \ne
   \ell`.
3. **The class number** `\#J_p(\mathbb{F}_p) = L(1)` comes from the
   numerator `L(T) = \sum_j a_j T^j` of the zeta function of the reduced
   curve [Stichtenoth]_ (Theorem 5.1.15): with `N_k` the number of places
   of degree one of the curve over `\mathbb{F}_{p^k}` and `S_k = p^k + 1 -
   N_k`, Newton's identities `j a_j = -\sum_{i=1}^j S_i a_{j-i}` give
   `a_1, \ldots, a_g`, and the functional equation `a_{2g-j} = p^{g-j}
   a_j` the others. The Weil bounds `(\sqrt p - 1)^{2g} \le L(1) \le
   (\sqrt p + 1)^{2g}` are checked.
4. **Counting the places.** The curve is moved by `x = N + 1/z` with `N`
   an element of `\mathbb{F}_p` where the curve is regular (the leading
   coefficient and the discriminant in `y` do not vanish), so that the
   places above `z = \infty` are the `n` unramified places above `x = N`.
   Above `z_0 \in \mathbb{F}_q` where the reduced equation `F(z_0, y)`
   keeps its degree and is squarefree, the places of degree one are the
   roots of `F(z_0, y)` in `\mathbb{F}_q` (`\gcd(F(z_0, y), y^q - y)`).
   Above the other `z_0` the fibre `A = \mathcal{O}/(z - z_0)\mathcal{O}`
   of the integral closure, an algebra of dimension `n` over
   `\mathbb{F}_q` given by the structure constants of an integral basis,
   is the product of local algebras whose residue fields
   `\mathbb{F}_{q^{d_i}}` are the residue fields of the places above
   `z_0`; the `q`-th power map `\varphi` is linear, kills the nilradical
   (`q > n`), and `\dim \ker(\varphi^m - 1) = \sum_i \gcd(d_i, m)`, a
   system with an invertible matrix (Smith's gcd matrix) for the numbers
   of places of each degree `d \le n`, of which the places of degree one
   are counted.

The finite fields are written by discrete logarithms
(:class:`LogarithmField`, Zech's logarithms for the sums), so that the
counts over `\mathbb{F}_{p^k}`, `k \le g`, are fast; the function fields
over `\mathbb{F}_p` are those of
:mod:`sympy_extras.polys.functionfields`. The module is native: it
imports no SymPy.

Examples
========

The elliptic curve `y^2 = x^3 + 1` has `6`, `12` and `12` points over
`\mathbb{F}_5`, `\mathbb{F}_7` and `\mathbb{F}_{11}`; its torsion over the
rationals has order `6`:

>>> from fractions import Fraction
>>> from sympy_extras.integrals.curves_torsion import class_number, torsion_bound
>>> curve = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]
>>> [class_number(curve, p, 1) for p in [5, 7, 11]]
[6, 12, 12]
>>> torsion_bound(curve, 1, None)
6

References
==========

.. [Trager] B. M. Trager, *Integration of algebraic functions*, PhD
   thesis, MIT, 1984, chapter 6 (the torsion of the divisors by
   reduction modulo primes).
.. [Bronstein] M. Bronstein, *Symbolic integration tutorial*, ISSAC 1998,
   section 2.
.. [Katz] N. M. Katz, *Galois properties of torsion points on abelian
   varieties*, Inventiones Math. 62 (1981), appendix (the reduction is
   injective on the torsion of order prime to the residue characteristic).
.. [Stichtenoth] H. Stichtenoth, *Algebraic function fields and codes*,
   2nd ed., Springer, 2009, chapter 5 (the zeta function, the
   L-polynomial, the class number `h = L(1)`, the Hasse–Weil bound).
"""
from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt, lcm
from typing import Final, Iterator, Optional, TypeVar

from sympy_extras.core.expr import Expr
from sympy_extras.core.symbol import Dummy
from sympy_extras.ntheory.factor_ import factorint
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.polys import densearith, densebasic, densetools, euclidtools
from sympy_extras.polys.domains.algebraicfield import AlgebraicField
from sympy_extras.polys.domains.domain import Domain, U
from sympy_extras.polys.domains.finitefield import FiniteField
from sympy_extras.polys.domains.fractionfield import FracElement
from sympy_extras.polys.domains.galoisfield import GaloisField
from sympy_extras.polys.domains.rationalfield import QQ
from sympy_extras.polys.functionfields import Element, FunctionField
from sympy_extras.polys.puiseux import factor_over, field_from_polynomial

__all__ = ['LogarithmField', 'ReducedCurve', 'reduce_curve', 'rational_places', 'l_polynomial', 'class_number',
           'jacobian_order', 'residue_degree', 'torsion_bound', 'square_root_torsion_bound', 'isolated_root',
           'torsion_divisors',
           'combined_bound', 'genus_of_orders', 'normal_basis_of', 'FIELD_SIZE_LIMIT', 'GOOD_PRIMES', 'MAX_PRIMES',
           'LARGEST_TORSION_ORDER']

#: the largest number of elements of the fields over which the places are
#: counted (the counts take a time proportional to it)
FIELD_SIZE_LIMIT: Final = 40000

#: the number of good primes whose class numbers are combined
GOOD_PRIMES: Final = 3

#: the number of primes tried for good reduction
PRIMES_TRIED: Final = 60

#: the largest order of a torsion point whose multiple of a divisor is
#: sought by the callers (a larger bound is not used as a proof: the search
#: of the large multiples takes long)
LARGEST_TORSION_ORDER: Final = 144

#: the most good primes whose class numbers are combined (more are added
#: after :data:`GOOD_PRIMES` while they lower the bound)
MAX_PRIMES: Final = 6

#: the coefficients of a function field
T = TypeVar('T')

#: a polynomial over a prime field, highest degree first
PrimePoly = list[int]

#: a plane curve over a prime field: its coefficients in `y` from the
#: highest degree, polynomials in the other variable
PrimeCurve = list[PrimePoly]


class LogarithmField(Domain[int]):
    """The finite field `\\mathbb{F}_{p^k}` with its elements written by
    their discrete logarithms: ``0`` is zero and ``1 + i`` is `g^i` for a
    primitive element `g`; a product adds the logarithms, a sum goes
    through Zech's logarithm `Z(i) = \\log(1 + g^i)` (a table of `p^k`
    entries).

    >>> from sympy_extras.integrals.curves_torsion import LogarithmField
    >>> F = LogarithmField(3, 2)
    >>> F.q, F.add(F.one, F.one) == F.from_int(2), F.mul(F.from_int(2), F.from_int(2)) == F.one
    (9, True, True)
    >>> sum(1 for a in F.elements() if F.is_zero(F.add(F.mul(a, a), F.one)))
    2
    """

    is_field = True
    is_ordered = False

    def __init__(self, p: int, k: int) -> None:
        F = GaloisField(p, k)
        q = p**k
        m = q - 1
        primes = list(factorint(m)) if m > 1 else []
        primitive: Optional[list[int]] = None
        for candidate in F.elements():
            if F.is_zero(candidate):
                continue
            if all(not F.is_one(F.pow(candidate, m // ell)) for ell in primes):
                primitive = candidate
                break
        if primitive is None:
            raise ValueError("no primitive element of GF(%d**%d)" % (p, k))
        logarithm: dict[tuple[int, ...], int] = {}
        powers: list[list[int]] = []
        power = F.one
        for i in range(m):
            logarithm[tuple(power)] = i
            powers.append(power)
            power = F.mul(power, primitive)
        zech = [0] * m
        for i in range(m):
            total = F.add(F.one, powers[i])
            zech[i] = logarithm[tuple(total)] + 1 if total else 0
        self.p: Final[int] = p
        self.k: Final[int] = k
        self.q: Final[int] = q
        self._m: Final[int] = m
        self._zech: Final[list[int]] = zech
        self._prime: Final[list[int]] = [0] + [logarithm[tuple(F.from_int(c))] + 1 for c in range(1, p)]
        self._minus_one: Final[int] = logarithm[tuple(F.from_int(-1))] + 1
        self.characteristic = p
        self.name = 'GF(%d**%d)' % (p, k) if k > 1 else 'GF(%d)' % p

    @property
    def zero(self) -> int:
        return 0

    @property
    def one(self) -> int:
        return 1

    def is_zero(self, a: int) -> bool:
        return a == 0

    def is_one(self, a: int) -> bool:
        return a == 1

    def add(self, a: int, b: int) -> int:
        if not a:
            return b
        if not b:
            return a
        d = b - a
        if d < 0:
            d += self._m
        z = self._zech[d]
        if not z:
            return 0
        t = a + z - 2
        if t >= self._m:
            t -= self._m
        return t + 1

    def neg(self, a: int) -> int:
        return self.mul(a, self._minus_one)

    def sub(self, a: int, b: int) -> int:
        return self.add(a, self.mul(b, self._minus_one))

    def mul(self, a: int, b: int) -> int:
        if not a or not b:
            return 0
        t = a + b - 2
        if t >= self._m:
            t -= self._m
        return t + 1

    def pow(self, a: int, n: int) -> int:
        if not a:
            if n < 0:
                raise ZeroDivisionError("zero has no inverse")
            return 1 if n == 0 else 0
        return ((a - 1) * n) % self._m + 1

    def invert(self, a: int) -> int:
        if not a:
            raise ZeroDivisionError("zero has no inverse")
        return (1 - a) % self._m + 1

    def quo(self, a: int, b: int) -> int:
        return self.mul(a, self.invert(b))

    def exquo(self, a: int, b: int) -> int:
        return self.mul(a, self.invert(b))

    def rem(self, a: int, b: int) -> int:
        if not b:
            raise ZeroDivisionError("division by zero")
        return 0

    def gcd(self, a: int, b: int) -> int:
        return 1 if a or b else 0

    def from_int(self, n: int) -> int:
        return self._prime[n % self.p]

    def convert(self, a: U, K: Domain[U]) -> int:
        if isinstance(a, int) and isinstance(K, FiniteField) and K.p == self.p:
            return self.from_int(a)
        raise ValueError('no conversion from %s to %s' % (K, self.name))

    def to_expr(self, a: int) -> Expr:
        raise ValueError('the elements of %s by logarithms have no expression' % self.name)

    def elements(self) -> Iterator[int]:
        return iter(range(self.q))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LogarithmField) and other.p == self.p and other.k == self.k

    def __hash__(self) -> int:
        return hash(('LogarithmField', self.p, self.k))


def _modular(c: Fraction, p: int) -> int:
    """The rational ``c`` modulo ``p`` (``ValueError`` when ``p`` divides
    its denominator)."""
    if c.denominator % p == 0:
        raise ValueError("%s is not integral at %d" % (c, p))
    return c.numerator * pow(c.denominator, -1, p) % p


def _distinct_roots(g: list[int], K: LogarithmField) -> int:
    """The number of distinct roots of ``g`` (over ``K``, nonzero) in
    ``K``: the degree of `\\gcd(g, y^q - y)`."""
    d = densebasic.dup_degree(g)
    if d <= 0:
        return 0
    if d == 1:
        return 1
    g = densetools.dup_monic(g, K)
    result: list[int] = [K.one]
    base: list[int] = [K.one, K.zero]
    e = K.q
    while e:
        if e & 1:
            result = densearith.dup_rem(densearith.dup_mul(result, base, K), g, K)
        e >>= 1
        if e:
            base = densearith.dup_rem(densearith.dup_mul(base, base, K), g, K)
    difference = densearith.dup_sub(result, [K.one, K.zero], K)
    common = euclidtools.dup_gcd(g, difference, K) if difference else g
    return densebasic.dup_degree(common)


class ReducedCurve:
    """The reduction modulo a good prime ``p`` of a plane curve over the
    rationals, moved by `x = N + 1/z`: the curve in `z` and `y`, an
    integral basis of its function field over `\\mathbb{F}_p` with the
    structure constants (``table[i][j]`` the coordinates of `w_i w_j`,
    polynomials in `z`) and the coordinates of `1`, the genus, and the
    equation at `x = N` (the places above `z = \\infty`)."""

    def __init__(self, p: int, N: int, curve: PrimeCurve, table: list[list[list[PrimePoly]]], identity: list[int],
                 genus: int, at_N: PrimePoly) -> None:
        self.p: Final[int] = p
        self.N: Final[int] = N
        self.curve: Final[PrimeCurve] = curve
        self.table: Final[list[list[list[PrimePoly]]]] = table
        self.identity: Final[list[int]] = identity
        self.genus: Final[int] = genus
        self.at_N: Final[PrimePoly] = at_N


def normal_basis_of(E: FunctionField[T]) -> tuple[list[Element[T]], list[int]]:
    """An integral basis of ``E`` normal at infinity and its pole orders
    there: Trager's normalisation ([Trager]_, chapter 2), the same steps
    as :meth:`~sympy_extras.polys.functionfields.FunctionField.normal_basis`
    (the same basis), with the coordinates of the basis in the local basis
    at infinity computed once and updated with the basis instead of
    computed again at every step (most of the time of the
    normalisation). While the leading forms `x^{-k_i} w_i` at infinity
    (`k_i` the pole orders) are linearly dependent over the constants,
    a relation `\\sum_i c_i x^{-k_i} w_i` lowers the pole order of
    `\\sum_i c_i x^{k - k_i} w_i` (`k` the largest `k_i` with `c_i \\ne 0`),
    which replaces the last `w_i` of order `k` in the relation.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.polys.domains import QQ
    >>> from sympy_extras.polys.functionfields import function_field
    >>> from sympy_extras.integrals.curves_torsion import normal_basis_of
    >>> x, y = symbols('x y')
    >>> basis, orders = normal_basis_of(function_field(y**2 - x**3 - 1, x, y, QQ))
    >>> [w.as_expr() for w in basis], orders
    ([1, y], [0, 2])
    """
    basis = list(E.integral_basis())
    local = E.local_basis_at_infinity()
    K = E.K
    Kx = E.Kx
    n = E.n
    rows = [E.coordinates(w, local) for w in basis]
    while True:
        orders = [_pole_order(row) for row in rows]
        leading = [[_value_at_infinity(c, k, K) for c in row] for row, k in zip(rows, orders)]
        transposed = [[leading[i][j] for i in range(n)] for j in range(n)]
        kernel = K.nullspace(transposed, n)
        if not kernel:
            return basis, orders
        vector = kernel[0]
        k = max(orders[i] for i in range(n) if not K.is_zero(vector[i]))
        replaced = max(i for i in range(n) if not K.is_zero(vector[i]) and orders[i] == k)
        combination = E.zero()
        row = [Kx.zero] * n
        for i in range(n):
            if not K.is_zero(vector[i]):
                scale = Kx.from_ring([vector[i]] + [K.zero] * (k - orders[i]))
                combination = combination + basis[i].scaled(scale)
                row = [Kx.add(a, Kx.mul(scale, b)) if b.numer else a for a, b in zip(row, rows[i])]
        basis[replaced] = combination
        rows[replaced] = row


def _pole_order(row: list[FracElement[T]]) -> int:
    """The pole order at infinity of the element with the coordinates
    ``row`` in the local basis at infinity."""
    orders = [densebasic.dup_degree(c.numer) - densebasic.dup_degree(c.denom) for c in row if c.numer]
    if not orders:
        raise ValueError("the pole order of zero")
    return max(orders)


def _value_at_infinity(c: FracElement[T], k: int, K: Domain[T]) -> T:
    """The value at infinity of `x^{-k} c` for `c` of degree at most `k`."""
    if not c.numer or densebasic.dup_degree(c.numer) - densebasic.dup_degree(c.denom) < k:
        return K.zero
    return K.quo(c.numer[0], c.denom[0])


def genus_of_orders(orders: list[int]) -> Optional[int]:
    """The genus `\\sum_i k_i - n + 1` of a function field from the pole
    orders `k_i` at infinity of an integral basis normal there, ``None``
    when the field of constants is larger than the ground field (more
    than one element of the basis is regular everywhere): `\\dim L(m
    D_\\infty) = \\sum_i \\max(0, m - k_i + 1)` against Riemann–Roch for
    large `m` ([Trager]_, chapter 2).

    >>> from sympy_extras.integrals.curves_torsion import genus_of_orders
    >>> genus_of_orders([0, 2]), genus_of_orders([0, 2, 3]), genus_of_orders([0, 0])
    (1, 3, None)
    """
    if sum(max(0, 1 - k) for k in orders) != 1:
        return None
    return sum(orders) - len(orders) + 1


def reduce_curve(curve: list[list[Fraction]], p: int) -> Optional[ReducedCurve]:
    """The reduction modulo ``p`` of the curve with these coefficients in
    `y` (from the highest degree; polynomials in `x` with rational
    coefficients, highest degree first), or ``None`` when ``p`` is not a
    prime of good reduction found here: ``p`` at most the degree in `y`, a
    coefficient not integral at ``p``, a degree drop, a discriminant
    vanishing modulo ``p``, no regular point `x = N` over `\\mathbb{F}_p`,
    a larger field of constants or another genus than ``curve`` over the
    rationals."""
    n = len(curve) - 1
    if p <= n or n < 1:
        return None
    Fp = FiniteField(p)
    try:
        reduced = [densebasic.dup_strip([_modular(c, p) for c in coefficient], Fp) for coefficient in curve]
    except ValueError:
        return None
    if not reduced[0]:
        return None
    # the genus over the rationals
    over_q = FunctionField([list(c) for c in curve], Dummy('x'), Dummy('y'), QQ)
    genus_q = genus_of_orders(normal_basis_of(over_q)[1])
    if genus_q is None:
        return None
    return _reduce(reduced, p, genus_q)


def _reduce(reduced: PrimeCurve, p: int, genus: int) -> Optional[ReducedCurve]:
    """The data of :class:`ReducedCurve` for the curve ``reduced`` over
    `\\mathbb{F}_p`, ``None`` unless it has the genus ``genus`` and the
    field of constants `\\mathbb{F}_p`."""
    Fp = FiniteField(p)
    N: Optional[int] = None
    for candidate in range(p):
        values = [densetools.dup_eval(c, candidate, Fp) for c in reduced]
        if not values[0]:
            continue
        g = densebasic.dup_strip(values, Fp)
        if densebasic.dup_degree(euclidtools.dup_gcd(g, densetools.dup_diff(g, 1, Fp), Fp)) == 0:
            N = candidate
            break
    if N is None:
        return None
    at_N = densebasic.dup_strip([densetools.dup_eval(c, N, Fp) for c in reduced], Fp)
    # x = (N z + 1)/z: z^d c(N + 1/z)
    d = max(densebasic.dup_degree(c) for c in reduced if c)
    A: PrimePoly = densebasic.dup_strip([N, 1], Fp)
    B: PrimePoly = [1, 0]
    curve_z: PrimeCurve = []
    for c in reduced:
        total: PrimePoly = []
        degree = len(c) - 1
        for i, a in enumerate(c):
            if a:
                k = degree - i
                term = densearith.dup_mul(densearith.dup_pow(A, k, Fp), densearith.dup_pow(B, d - k, Fp), Fp)
                total = densearith.dup_add(total, densearith.dup_mul_ground(term, a, Fp), Fp)
        curve_z.append(total)
    try:
        E: FunctionField[int] = FunctionField(curve_z, Dummy('z'), Dummy('y'), Fp)
        basis, orders = normal_basis_of(E)
        genus_p = genus_of_orders(orders)
        if genus_p is None or genus_p != genus:
            return None
        # the products are symmetric: each pair once
        table: list[list[list[PrimePoly]]] = [[[] for _ in basis] for _ in basis]
        for i, w in enumerate(basis):
            for j in range(i, len(basis)):
                table[i][j] = _polynomial_coordinates(E, w * basis[j], basis)
                table[j][i] = table[i][j]
        identity_polys = _polynomial_coordinates(E, E.one(), basis)
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None
    identity: list[int] = []
    for c in identity_polys:
        if densebasic.dup_degree(c) > 0:
            return None
        identity.append(c[0] if c else 0)
    return ReducedCurve(p, N, curve_z, table, identity, genus, at_N)


def _polynomial_coordinates(E: FunctionField[int], e: Element[int], basis: list[Element[int]]) -> list[PrimePoly]:
    """The coordinates of an integral element ``e`` in the integral
    ``basis``: polynomials (``ValueError`` otherwise)."""
    result: list[PrimePoly] = []
    for c in E.coordinates(e, basis):
        if densebasic.dup_degree(c.denom) > 0:
            raise ValueError("an element which is not integral")
        if not c.numer:
            result.append([])
            continue
        inverse = E.K.invert(c.denom[0])
        result.append(densearith.dup_mul_ground(c.numer, inverse, E.K))
    return result


def rational_places(curve: ReducedCurve, K: LogarithmField) -> int:
    """The number of places of degree one of the reduced curve over the
    field ``K`` (an extension of its prime field): the points above
    `z = \\infty` (the roots of the equation at `x = N`), the roots of
    `F(z_0, y)` above the regular `z_0`, and the places of degree one in
    the fibres of the integral closure above the other `z_0`.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import LogarithmField, rational_places, reduce_curve
    >>> C = reduce_curve([[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]], 7)
    >>> rational_places(C, LogarithmField(7, 1)), rational_places(C, LogarithmField(7, 2))
    (12, 48)
    """
    n = len(curve.curve) - 1
    count = _distinct_roots([K.from_int(c) for c in curve.at_N], K)
    coefficients = [[K.from_int(a) for a in c] for c in curve.curve]
    table_K: Optional[list[list[list[list[int]]]]] = None
    for z0 in K.elements():
        values = []
        for c in coefficients:
            value = 0
            for a in c:
                value = K.add(K.mul(value, z0), a)
            values.append(value)
        g = values
        if values[0]:
            derivative = densetools.dup_diff(g, 1, K)
            if derivative and densebasic.dup_degree(euclidtools.dup_gcd(g, derivative, K)) == 0:
                count += _distinct_roots(g, K)
                continue
        if table_K is None:
            table_K = [[[[K.from_int(a) for a in c] for c in row] for row in rows] for rows in curve.table]
        count += _fibre_places(table_K, [K.from_int(c) for c in curve.identity], z0, n, K)
    return count


def _fibre_places(table_K: list[list[list[list[int]]]], identity: list[int], z0: int, n: int, K: LogarithmField
                  ) -> int:
    """The number of places of degree one in the fibre above `z_0` of
    the integral closure, from the structure constants (polynomials over
    ``K``) of an integral basis: `\\dim \\ker(\\varphi^m - 1) = \\sum_i
    \\gcd(d_i, m)` for the `q`-th power map `\\varphi`, solved for the
    number of residue degrees `d_i = 1`."""
    table: list[list[list[int]]] = []
    for row in table_K:
        table_row: list[list[int]] = []
        for c in row:
            entry = []
            for poly in c:
                value = 0
                for a in poly:
                    value = K.add(K.mul(value, z0), a)
                entry.append(value)
            table_row.append(entry)
        table.append(table_row)

    def multiply(u: list[int], v: list[int]) -> list[int]:
        w = [0] * n
        for i in range(n):
            ui = u[i]
            if not ui:
                continue
            row = table[i]
            for j in range(n):
                vj = v[j]
                if not vj:
                    continue
                c = K.mul(ui, vj)
                t = row[j]
                for k in range(n):
                    if t[k]:
                        w[k] = K.add(w[k], K.mul(c, t[k]))
        return w

    def power(u: list[int], e: int) -> list[int]:
        result = list(identity)
        base = list(u)
        while e:
            if e & 1:
                result = multiply(result, base)
            e >>= 1
            if e:
                base = multiply(base, base)
        return result

    # the matrix of the q-th power map (rows: the images of the basis)
    frobenius = [power([K.one if j == i else 0 for j in range(n)], K.q) for i in range(n)]
    dimensions: list[int] = []
    current = [list(row) for row in frobenius]
    for m in range(1, n + 1):
        if m > 1:
            current = [[_dot([row[i] for i in range(n)], [frobenius[i][j] for i in range(n)], K) for j in range(n)]
                       for row in current]
        shifted = [{j: (K.sub(current[i][j], K.one) if i == j else current[i][j]) for j in range(n)}
                   for i in range(n)]
        rows = [{j: v for j, v in row.items() if v} for row in shifted]
        rank = len(K.sparse_echelon([row for row in rows if row]))
        dimensions.append(n - rank)
    # sum_d c_d gcd(d, m) = D_m: the gcd matrix is invertible
    system: list[dict[int, Fraction]] = []
    for m in range(1, n + 1):
        equation = {d - 1: Fraction(gcd(d, m)) for d in range(1, n + 1)}
        equation[n] = Fraction(-dimensions[m - 1])
        system.append(equation)
    echelon = QQ.sparse_echelon(system)
    solution = {min(equation): -equation.get(n, Fraction(0)) for equation in echelon}
    c1 = solution.get(0)
    if c1 is None or c1.denominator != 1 or c1 < 0:
        raise ArithmeticError("the fibre above a point has no consistent residue degrees")
    return int(c1)


def _dot(a: list[int], b: list[int], K: LogarithmField) -> int:
    total = 0
    for u, v in zip(a, b):
        if u and v:
            total = K.add(total, K.mul(u, v))
    return total


def l_polynomial(curve: ReducedCurve) -> list[int]:
    """The numerator `L(T) = \\sum_{j=0}^{2g} a_j T^j` of the zeta
    function of the reduced curve over `\\mathbb{F}_p`, from the numbers
    of places of degree one over `\\mathbb{F}_{p^k}`, `k \\le g`, by
    Newton's identities and the functional equation
    `a_{2g-j} = p^{g-j} a_j` ([Stichtenoth]_, chapter 5); coefficients
    from the lowest degree. ``ArithmeticError`` when the counts are not
    those of a curve of genus `g` (a coefficient which is not an integer,
    the Weil bounds violated).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import l_polynomial, reduce_curve
    >>> l_polynomial(reduce_curve([[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]], 7))
    [1, 4, 7]
    """
    p = curve.p
    g = curve.genus
    counts = [rational_places(curve, LogarithmField(p, k)) for k in range(1, g + 1)]
    S = [p**k + 1 - counts[k - 1] for k in range(1, g + 1)]
    a = [1]
    for j in range(1, g + 1):
        total = sum(S[i - 1] * a[j - i] for i in range(1, j + 1))
        if total % j:
            raise ArithmeticError("the counts of places are not those of a curve")
        a.append(-total // j)
    full = a + [p**(g - j) * a[j] for j in range(g - 1, -1, -1)]
    h = sum(full)
    # (sqrt(p) - 1)^(2g) <= h <= (sqrt(p) + 1)^(2g), with integer roots
    root = isqrt(p)
    if h < (root - 1)**(2 * g) or h > (root + 2)**(2 * g):
        raise ArithmeticError("the class number violates the Weil bounds")
    return full


def class_number(curve: list[list[Fraction]], p: int, genus: int, f: int = 1) -> Optional[int]:
    """The number of points over `\\mathbb{F}_{p^f}` of the Jacobian of the
    reduction modulo ``p`` of the curve (its coefficients in `y` from the
    highest degree, polynomials in `x` over the rationals), `L(1)` for
    `f = 1` (:func:`jacobian_order` of the L-polynomial otherwise), or
    ``None`` when ``p`` is not a prime of good reduction or the reduction
    has not the genus ``genus``.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import class_number
    >>> y2_quintic = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(0), Fraction(-1),
    ...                                   Fraction(-1)]]
    >>> class_number(y2_quintic, 5, 2), class_number(y2_quintic, 5, 2, 2)
    (36, 1296)
    """
    L = _l_polynomial_at(curve, p, genus)
    if L is None:
        return None
    return jacobian_order(L, p, f)


def _l_polynomial_at(curve: list[list[Fraction]], p: int, genus: int) -> Optional[list[int]]:
    """The L-polynomial of the reduction modulo ``p`` of the curve, or
    ``None`` when ``p`` is not a prime of good reduction found here (see
    :func:`class_number`)."""
    Fp = FiniteField(p)
    n = len(curve) - 1
    if p <= n:
        return None
    try:
        reduced = [densebasic.dup_strip([_modular(c, p) for c in coefficient], Fp) for coefficient in curve]
    except ValueError:
        return None
    if not reduced[0]:
        return None
    if p**genus > FIELD_SIZE_LIMIT:
        return None
    data = _reduce(reduced, p, genus)
    if data is None:
        return None
    return l_polynomial(data)


def jacobian_order(L: list[int], p: int, f: int) -> int:
    """The number of points over `\\mathbb{F}_{p^f}` of the Jacobian of a
    curve over `\\mathbb{F}_p` with the L-polynomial ``L`` (coefficients
    from the lowest degree): `\\prod_i (1 - \\alpha_i^f)` for `L(T) =
    \\prod_i (1 - \\alpha_i T)` ([Stichtenoth]_, 5.1.15 and 5.1.17: the
    L-polynomial of the constant field extension of degree `f` has the
    reciprocal roots `\\alpha_i^f`), from the power sums of the
    `\\alpha_i` by Newton's identities, in integers.

    >>> from sympy_extras.integrals.curves_torsion import jacobian_order
    >>> jacobian_order([1, 4, 7], 7, 1), jacobian_order([1, 4, 7], 7, 2)
    (12, 48)
    """
    two_g = len(L) - 1
    if two_g == 0:
        return 1
    # L(T) = sum_j (-1)^j e_j T^j, e_j the elementary symmetric functions
    e = [(-1)**j * L[j] for j in range(two_g + 1)]
    # the power sums s_k of the alpha_i, k <= 2 g f
    s = [two_g]
    for k in range(1, two_g * f + 1):
        total = (-1)**(k - 1) * k * e[k] if k <= two_g else 0
        for i in range(1, min(k - 1, two_g) + 1):
            total += (-1)**(i - 1) * e[i] * s[k - i]
        s.append(total)
    # the elementary symmetric functions of the alpha_i^f from their power
    # sums s_(k f)
    E = [1]
    for k in range(1, two_g + 1):
        total = 0
        for i in range(1, k + 1):
            total += (-1)**(i - 1) * E[k - i] * s[i * f]
        if total % k:
            raise ArithmeticError("the L-polynomial has no integral power sums")
        E.append(total // k)
    return sum((-1)**k * E[k] for k in range(two_g + 1))


def residue_degree(minpoly: Optional[list[Fraction]], p: int) -> Optional[int]:
    """The least residue degree of the primes above ``p`` of the number
    field `K = \\mathbb{Q}(\\theta)`, `\\theta` a root of the irreducible
    ``minpoly`` (rational coefficients, highest degree first; ``None`` or
    a linear polynomial for the rationals, `1`), found by Dedekind and
    Kummer: the least degree of an irreducible factor of multiplicity one
    of the minimal polynomial modulo ``p`` (with integer coefficients, its
    leading coefficient prime to ``p``); ``None`` when there is none (the
    prime may ramify or divide the index of `\\mathbb{Z}[\\theta]`).

    A factor `\\bar g` of multiplicity one gives the prime `\\mathfrak{q} =
    (p, g(\\theta))` of `R = \\mathbb{Z}_{(p)}[\\theta]` (`\\theta` is
    integral over `\\mathbb{Z}_{(p)}`): `R_{\\mathfrak{q}}/p R_{\\mathfrak{q}}`
    is the localisation of `\\mathbb{F}_p[t]/(\\bar m)` at `\\bar g`, which
    is the field `\\mathbb{F}_p[t]/(\\bar g)`, so the maximal ideal of the
    one-dimensional noetherian local domain `R_{\\mathfrak{q}}` is generated
    by `p`: it is a discrete valuation ring, the local ring of the ring of
    integers of `K` at a prime `\\mathfrak{p}` above `p` with the residue
    field `\\mathbb{F}_{p^{\\deg g}}` ([Neukirch]_, I.8.3 and its proof).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import residue_degree
    >>> cyclotomic = [Fraction(1), Fraction(1), Fraction(1)]
    >>> residue_degree(cyclotomic, 5), residue_degree(cyclotomic, 7), residue_degree(cyclotomic, 3)
    (2, 1, None)
    """
    if minpoly is None or len(minpoly) <= 2:
        return 1
    common = 1
    for c in minpoly:
        common = lcm(common, c.denominator)
    integral = [c.numerator * (common // c.denominator) for c in minpoly]
    if integral[0] % p == 0:
        return None
    Fp = FiniteField(p)
    m = densetools.dup_monic(densebasic.dup_strip([c % p for c in integral], Fp), Fp)
    derivative = densetools.dup_diff(m, 1, Fp)
    if not derivative:
        return None
    repeated = euclidtools.dup_gcd(m, derivative, Fp)
    # the product of the irreducible factors of multiplicity prime to p, less
    # those of multiplicity above one (they divide the gcd with m')
    distinct = densearith.dup_quo(m, repeated, Fp)
    simple = densearith.dup_quo(distinct, euclidtools.dup_gcd(distinct, repeated, Fp), Fp)
    d = densebasic.dup_degree(simple)
    if d <= 0:
        return None
    t: PrimePoly = [1, 0]
    power = densearith.dup_rem(t, simple, Fp)
    for f in range(1, d + 1):
        # t^(p^f) modulo the simple part: its gcd with t^(p^f) - t is the
        # product of its irreducible factors of degree dividing f
        power = _power_modulo(power, p, simple, Fp)
        difference = densearith.dup_sub(power, densearith.dup_rem(t, simple, Fp), Fp)
        if not difference or densebasic.dup_degree(euclidtools.dup_gcd(simple, difference, Fp)) > 0:
            return f
    raise ArithmeticError("no irreducible factor found")  # pragma: no cover (the degree of a factor is at most d)


def _power_modulo(a: PrimePoly, e: int, g: PrimePoly, K: FiniteField) -> PrimePoly:
    """`a^e` modulo ``g`` over the prime field ``K``."""
    result: PrimePoly = [1]
    base = a
    while e:
        if e & 1:
            result = densearith.dup_rem(densearith.dup_mul(result, base, K), g, K)
        e >>= 1
        if e:
            base = densearith.dup_rem(densearith.dup_mul(base, base, K), g, K)
    return result


def combined_bound(orders: list[tuple[int, int]]) -> int:
    """The bound `B = \\prod_\\ell \\ell^{e_\\ell}` on the order of the
    torsion from the class numbers ``(p, h_p)`` of at least two good
    primes: `e_\\ell` the least `v_\\ell(h_p)` over the primes `p \\ne
    \\ell` (the reduction is injective on the torsion prime to `p`).

    >>> from sympy_extras.integrals.curves_torsion import combined_bound
    >>> combined_bound([(5, 6), (7, 12), (11, 12)])
    6
    >>> combined_bound([(5, 10), (7, 5)])
    5
    """
    if len(orders) < 2:
        raise ValueError("two primes at least are needed")
    candidates: set[int] = set()
    for _, h in orders:
        candidates.update(factorint(h))
    bound = 1
    for ell in sorted(candidates):
        exponents: list[int] = []
        for p, h in orders:
            if p == ell:
                continue
            v = 0
            while h % ell == 0:
                h //= ell
                v += 1
            exponents.append(v)
        if exponents:
            bound *= ell**min(exponents)
    return bound


def torsion_bound(curve: list[list[Fraction]], genus: int, minpoly: Optional[list[Fraction]]) -> Optional[int]:
    """A multiple `B` of the order of every torsion point of the Jacobian
    `J(K)` of the curve (coefficients in `y` from the highest degree,
    polynomials in `x` over the rationals, irreducible, of genus
    ``genus``) over the number field `K` of the minimal polynomial
    ``minpoly`` (``None`` for the rationals), from the class numbers of
    its reductions modulo good primes (see the module docstring); ``None``
    when fewer than two good primes are found within the limits
    (:data:`FIELD_SIZE_LIMIT`, :data:`PRIMES_TRIED`).

    For each good prime `p` a prime `\\mathfrak{p}` of `K` above it is
    taken, of the least residue degree `f` found by
    :func:`residue_degree`, and the number of points of the reduced
    Jacobian over its residue field `\\mathbb{F}_{p^f}` by
    :func:`jacobian_order`: `J(K)` embeds into `J(K_{\\mathfrak{p}})`, the
    Jacobian has good reduction at `\\mathfrak{p}` (it has at `p`: the
    module docstring), so the reduction `J(K_{\\mathfrak{p}}) \\to
    J_p(\\mathbb{F}_{p^f})` is injective on the torsion prime to `p`
    ([Katz]_; the kernel of the reduction is the group of a formal group,
    without torsion prime to `p`) and the order of a torsion point divides
    `p^k \\#J_p(\\mathbb{F}_{p^f})`; :func:`combined_bound` combines the
    primes. The primes of residue degree one come first; with other
    degrees (a field `K` with few primes of degree one) the class numbers
    are larger; primes are added while they lower the bound, up to
    :data:`MAX_PRIMES` (:func:`_enough`).

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import torsion_bound
    >>> fermat_cubic = [[Fraction(1)], [], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]
    >>> torsion_bound(fermat_cubic, 1, None)
    3

    Over the field of a root of `t^3 + t + 1`, whose primes above `5`,
    `7` and `19` have residue degree three:

    >>> elliptic = [[Fraction(1)], [], [Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)]]
    >>> torsion_bound(elliptic, 1, [Fraction(1), Fraction(0), Fraction(1), Fraction(1)])
    6
    """
    if genus == 0:
        return 1
    n = len(curve) - 1
    orders: list[tuple[int, int]] = []
    others: list[tuple[int, int]] = []
    p = max(2, n)
    for _ in range(PRIMES_TRIED):
        p = nextprime(p)
        if p**genus > FIELD_SIZE_LIMIT:
            break
        f = residue_degree(minpoly, p)
        if f is None:
            continue
        if f > 1:
            # tried after the primes of degree one
            others.append((f, p))
            continue
        if _with_prime(orders, curve, p, genus, 1) and _enough(orders):
            return combined_bound(orders)
    others.sort()
    for f, p in others:
        if len(orders) >= 2 and _enough(orders):
            break
        _with_prime(orders, curve, p, genus, f)
    if len(orders) < 2:
        return None
    return combined_bound(orders)


def _with_prime(orders: list[tuple[int, int]], curve: list[list[Fraction]], p: int, genus: int, f: int) -> bool:
    """Adds ``(p, #J_p(F_{p^f}))`` to ``orders`` when ``p`` is a good
    prime; whether it is."""
    try:
        h = class_number(curve, p, genus, f)
    except ArithmeticError:
        h = None
    if h is None:
        return False
    orders.append((p, h))
    return True


def _enough(orders: list[tuple[int, int]]) -> bool:
    """Whether the bound from ``orders`` needs no more primes: it is one,
    :data:`MAX_PRIMES` primes are combined, or more than
    :data:`GOOD_PRIMES` are and the last two did not lower it (a smaller
    bound saves the search of the large multiples, the costly part)."""
    if len(orders) < 2:
        return False
    bound = combined_bound(orders)
    if bound == 1 or len(orders) >= MAX_PRIMES:
        return True
    return len(orders) > GOOD_PRIMES and combined_bound(orders[:-2]) == bound


def torsion_divisors(bound: int) -> list[int]:
    """The possible orders above one of a torsion point whose order
    divides ``bound``: its divisors greater than one, increasing.

    >>> from sympy_extras.integrals.curves_torsion import torsion_divisors
    >>> torsion_divisors(12), torsion_divisors(1)
    ([2, 3, 4, 6, 12], [])
    """
    divisors = [1]
    for prime, exponent in factorint(bound).items():
        divisors = [d * prime**e for d in divisors for e in range(exponent + 1)]
    return sorted(d for d in divisors if d > 1)


def square_root_torsion_bound(Q: list[Fraction], minpoly: Optional[list[Fraction]]) -> Optional[int]:
    """:func:`torsion_bound` for the hyperelliptic curve `y^2 = Q(x)`
    (``Q`` squarefree with rational coefficients, highest degree first)
    over the number field of a root of ``minpoly`` (``None`` for the
    rationals); `1` for genus zero, ``None`` when ``Q`` is not squarefree
    or no bound is found.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import square_root_torsion_bound
    >>> square_root_torsion_bound([Fraction(1), Fraction(0), Fraction(0), Fraction(1)], None)
    6
    """
    Q = densebasic.dup_strip(list(Q), QQ)
    d = densebasic.dup_degree(Q)
    if d < 1 or densebasic.dup_degree(euclidtools.dup_gcd(Q, densetools.dup_diff(Q, 1, QQ), QQ)) > 0:
        return None
    genus = (d - 1) // 2
    if genus == 0:
        return 1
    return torsion_bound([[Fraction(1)], [], [-c for c in Q]], genus, minpoly)


def isolated_root(T: list[Fraction], polynomials: list[list[Fraction]]) -> bool:
    """Whether a root `\\alpha` of the irreducible ``T`` (rational
    coefficients, highest degree first) is outside the span over the
    rationals of the roots of ``polynomials`` (rational coefficients, ``T``
    may be among them) which are not rational multiples of `\\alpha`.

    Then a linear form over the rationals on the span of all those roots
    is `1` at `\\alpha` and `0` at the others; this is what makes the divisor
    of the places of residues `q \\alpha` alone one of Trager's divisors.

    The test, exact: with `N` a normal closure, `H = \\operatorname{Gal}(N /
    \\mathbb{Q}(\\alpha))` and `\\pi = |H|^{-1} \\sum_{h \\in H} h`, a
    linear relation `\\alpha = \\sum_i c_i \\beta_i` gives `\\alpha = \\sum_i
    c_i \\pi(\\beta_i)`, and `\\pi(\\beta)` is the mean of the roots of the
    minimal polynomial of `\\beta` over `\\mathbb{Q}(\\alpha)` (the orbit of
    `\\beta` under `H`); so `\\alpha` is isolated when it is not in the span
    of these means over the irreducible factors over
    `\\mathbb{Q}(\\alpha)` of the ``polynomials``, other than the linear
    factors `t - q \\alpha`, a question of linear algebra over the
    rationals in `\\mathbb{Q}(\\alpha)`.

    >>> from fractions import Fraction
    >>> from sympy_extras.integrals.curves_torsion import isolated_root
    >>> cubic = [Fraction(1), Fraction(0), Fraction(-1), Fraction(-1)]    # trace 0: a relation
    >>> isolated_root(cubic, [cubic]), isolated_root([Fraction(1), Fraction(-1), Fraction(0), Fraction(-1)], [])
    (False, True)
    """
    L = field_from_polynomial(T)
    if L.degree == 1:
        return False
    alpha = L.alpha
    means: list[list[Fraction]] = []
    for P in polynomials:
        for factor, _ in factor_over(L, [L.from_rational(c) for c in P]):
            d = len(factor) - 1
            if d < 1:
                continue
            # the factor is monic: the mean of its roots is -c_(d-1)/d
            mean = L.mul(L.neg(factor[1]), L.from_rational(Fraction(1, d)))
            if d == 1 and _rational_multiple(mean, alpha, L):
                continue
            means.append(_coordinates(mean, L))
    target = _coordinates(alpha, L)
    rank = _rational_rank(means)
    return _rational_rank(means + [target]) > rank


def _coordinates(c: list[Fraction], L: AlgebraicField) -> list[Fraction]:
    """The rational coordinates of ``c`` in the powers of the generator of
    ``L``, low degree first, padded to its degree."""
    coordinates = list(reversed(c))
    return coordinates + [Fraction(0)] * (L.degree - len(coordinates))


def _rational_multiple(c: list[Fraction], alpha: list[Fraction], L: AlgebraicField) -> bool:
    """Whether ``c`` is a rational multiple of ``alpha`` (nonzero)."""
    if not c:
        return True
    u, v = _coordinates(c, L), _coordinates(alpha, L)
    return all(u[i] * v[j] == u[j] * v[i] for i in range(len(u)) for j in range(i + 1, len(u)))


def _rational_rank(vectors: list[list[Fraction]]) -> int:
    rows = [{j: c for j, c in enumerate(v) if c} for v in vectors]
    return len(QQ.sparse_echelon([row for row in rows if row]))
