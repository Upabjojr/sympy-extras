r"""
The algebraic solutions of degree 1 and 2 of a Riccati equation over
``QQ(x)``, decided exactly: the special polynomials of a Riccati monomial
over ``QQ(x)`` (Kovacic's cases 1 and 2, complete).

Explanation
===========

A Riccati monomial ``t`` over ``k == QQ(x)`` (``Dt == a*t**2 + b*t + c``,
``a != 0``) has the special irreducible polynomials whose roots are the
solutions algebraic over ``k`` of the Riccati equation ``D(theta) ==
a*theta**2 + b*theta + c`` (Definition 3.4.2 of Bronstein's book: ``p |
Dp``). There are at most two such solutions over the algebraic closure of
``k`` when ``t`` is a monomial with no new constant: four solutions of a
Riccati equation have a constant cross ratio, so three algebraic ones and
``t`` would make ``t`` algebraic over ``k`` (the constants of an algebraic
extension of ``k(t)`` are algebraic over those of ``k(t)``). The set of
these solutions is stable under the automorphisms of the algebraic closure
of ``k`` over ``k``, so ``Sirr`` is one of:

* empty;
* ``{t - alpha1}`` or ``{t - alpha1, t - alpha2}`` with ``alpha_i`` in
  ``k``;
* ``{p}`` with ``p`` irreducible of degree 2 over ``k``, whose roots are
  conjugate: either in ``QQ(sqrt(d))(x)`` for a rational ``d`` (a
  *constant extension*, where ``p`` splits into two special polynomials of
  degree one once ``sqrt(d)`` is adjoined to the constants), or of degree
  2 over ``Qbar(x)`` (a *geometric* extension: Kovacic's case 2 proper).

With ``y == (p0/2 - omega)/a``, ``p0 == -(b + a'/a)``, the Riccati
equation becomes ``omega' + omega**2 == r`` with ``r == p0**2/4 + p0'/2 -
a*c`` (:func:`~.specials.riccati_normal_form`), an affine change of the
unknown over ``k``. This module computes, exactly over ``QQ``:

1. **Case 1**: all the solutions ``omega`` in ``QQ(x)`` (Kovacic 1986,
   Section 3.1). Every rational solution is ``omega0 + P'/P`` with
   ``omega0 == Sum(s(c)*[sqrt(r)]_c + alpha_c^s(c)/(x - c)) +
   s(oo)*[sqrt(r)]_oo`` built from the local data at the poles ``c`` of
   ``r`` and at infinity and ``P`` a polynomial solution of ``P'' +
   2*omega0*P' + (omega0' + omega0**2 - r)*P == 0`` of degree ``d ==
   alpha_oo - Sum(alpha_c)``. For ``omega`` in ``QQ(x)`` the residue at a
   pole ``c`` lies in ``QQ(c)`` and the choices of the signs are the same
   at conjugate poles (the residue is a polynomial in ``c`` over ``QQ``),
   so the poles are taken together, one irreducible factor ``h`` of the
   denominator of ``r`` over ``QQ`` at a time: the residue is a residue
   class ``rho`` modulo ``h`` (``(1 +- sqrt(1 + 4*b(c)))/2``, the square
   root taken in ``QQ(c)``), the polar part ``Sum(rho(c)/(x - c))`` is
   ``(rho*h' mod h)/h`` and ``Sum(alpha_c)`` is the trace of ``rho``.
2. **Case 2**: when case 1 gives nothing, all the ``phi`` in ``QQ(x)``
   such that ``exp(Integral(phi))`` solves the symmetric square ``Y''' -
   4*r*Y' - 2*r'*Y == 0`` (Kovacic 1986, Section 4.1): ``phi == omega1 +
   omega2`` for a pair of conjugate algebraic solutions, which are the
   roots of ``omega**2 - phi*omega + (phi'/2 + phi**2/2 - r)``. ``phi ==
   theta + P'/P`` with ``theta == Sum(e_c/(2*(x - c)))`` and ``e_c`` in
   Kovacic's sets ``E_c`` of integers, the same at conjugate poles (the
   residues of ``phi`` are rational), and ``P`` a polynomial solution of
   the third order equation of Kovacic's step 3. For a pair conjugate over
   a constant extension (``omega_i == A +- sqrt(d)*B``, ``A``, ``B`` in
   ``QQ(x)``) the residues of ``phi == 2*A == -B'/B`` are integers too,
   and the same sets apply.

Kovacic's case 3 (a finite primitive Galois group) cannot occur for a
monomial: every solution would be algebraic. When the polynomial solutions
of a step form a space of dimension 2 or more, every solution of the
Riccati equation is algebraic as well, and the tower is refused.

``NotImplementedError`` when the coefficients are not rational functions
over ``QQ`` (parameters, algebraic constants), at poles of order 4 or
more which are not rational, and when a square root in ``QQ(c)`` of a
residue field of degree 3 or more is needed (rare).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.integrals.risch.risch import DifferentialExtension
>>> from sympy_extras.integrals.risch.tower import TowerPoly
>>> from sympy_extras.integrals.risch.riccati import riccati_specials
>>> x, t = symbols('x t')
>>> tower = lambda Dt: DifferentialExtension.manual([TowerPoly.from_expr(1, x), TowerPoly.from_expr(Dt, t)])

``Dt == t**2 - x**2`` (Weber's equation ``z'' == x**2*z``): case 1 is
possible by the orders, but no exponent gives a polynomial of nonnegative
degree; no special polynomial.

>>> riccati_specials(tower(t**2 - x**2))
RiccatiSpecials(points=[], quadratic=None)

``Dt == t**2 + 2/x**2``: the solutions ``-m/x``, ``m**2 - m + 2 == 0``,
conjugate over ``QQ(sqrt(-7))``:

>>> riccati_specials(tower(t**2 + 2/x**2)).points
[(-1 + sqrt(7)*I)/(2*x), (-1 - sqrt(7)*I)/(2*x)]

``Dt == t**2 + (3 - 4*x)/(16*x**2)``: ``-1/(4*x) +- 1/(2*sqrt(x))``, a
special polynomial of degree 2 which stays irreducible over ``Qbar(x)``:

>>> riccati_specials(tower(t**2 + (3 - 4*x)/(16*x**2))).quadratic
TowerPoly(t**2 + t/(2*x) + (1 - 4*x)/(16*x**2), t)

References
==========

.. [Kovacic] J. J. Kovacic, An algorithm for solving second order linear
   homogeneous differential equations, J. Symbolic Computation 2 (1986),
   3-43: Sections 3.1 (case 1) and 4.1 (case 2).
.. [Bronstein] M. Bronstein, *Symbolic Integration I: Transcendental
   Functions*, 2nd edition, Springer, 2005: Section 3.4 (special
   polynomials).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product as cartesian
from math import isqrt
from typing import Final, Optional, Sequence

from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow
from sympy_extras.core.symbol import Symbol
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.factortools import dup_qq_factor
from .polymatrix import FieldMatrix
from .risch import DifferentialExtension
from .tower import RationalFunction, TowerPoly

__all__ = ['RiccatiSpecials', 'riccati_specials', 'rational_riccati_solutions', 'symmetric_square_solutions',
           'quadratic_cancellation_order']

_ZERO: Final[RationalFunction] = RationalFunction.from_int(0)
_ONE: Final[RationalFunction] = RationalFunction.from_int(1)


class RiccatiSpecials:
    """
    The special irreducible polynomials of a Riccati monomial: ``points``,
    the ``alpha`` of the special polynomials ``t - alpha`` of degree one
    (with the square root of a rational number when two of them are
    conjugate over a constant extension), and ``quadratic``, a special
    polynomial of degree 2 irreducible over ``Qbar(x)``, or ``None``.
    """

    __slots__ = ('points', 'quadratic')

    def __init__(self, points: list[RationalFunction], quadratic: Optional[TowerPoly]) -> None:
        self.points: Final[list[RationalFunction]] = points
        self.quadratic: Final[Optional[TowerPoly]] = quadratic

    def __repr__(self) -> str:
        return 'RiccatiSpecials(points=%s, quadratic=%s)' % (self.points, self.quadratic)


# ---------------------------------------------------------------------
# polynomials over QQ

def _rational(e: RationalFunction) -> Fraction:
    q = e.as_fraction()
    if q is None:
        raise NotImplementedError("riccati: the coefficient %s is not a rational number" % (e,))
    return q


def _dense(p: TowerPoly) -> list[Fraction]:
    return [_rational(c) for c in p.all_coeffs()]


def _poly(f: Sequence[Fraction], x: Symbol) -> TowerPoly:
    return TowerPoly.from_list([RationalFunction.from_fraction(c) for c in f], x)


def _fraction(e: RationalFunction, x: Symbol) -> tuple[TowerPoly, TowerPoly]:
    from .risch import frac_in
    num, den = frac_in(e, x, cancel=True)
    lc = den.LC()
    return num.quo_ground(lc), den.quo_ground(lc)


def _factor(p: TowerPoly, x: Symbol) -> list[tuple[TowerPoly, int]]:
    """The monic irreducible factors over ``QQ`` with their
    multiplicities."""
    _, factors = dup_qq_factor(_dense(p), QQ)
    return [(_poly(f, x).monic(), k) for f, k in factors if len(f) > 1]


def _rational_sqrt(q: Fraction) -> Optional[Fraction]:
    """The nonnegative square root of a rational number, or ``None``."""
    if q < 0:
        return None
    n, d = q.numerator, q.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn*rn == n and rd*rd == d:
        return Fraction(rn, rd)
    return None


def _sqrt_element(q: Fraction) -> RationalFunction:
    """``sqrt(q)`` for a rational number ``q`` as an element of the tower
    (``sqrt(n*d)/d``)."""
    n = q.numerator*q.denominator
    root = _rational_sqrt(Fraction(n))
    if root is not None:
        return RationalFunction.from_fraction(root/q.denominator)
    return RationalFunction.from_expr(Pow(Integer(n), Rational(1, 2)))/q.denominator


def _trace(rho: TowerPoly, h: TowerPoly) -> Fraction:
    """``Sum(rho(c))`` over the roots ``c`` of the monic ``h``."""
    R = (rho*h.diff()).rem(h)
    return _rational(R.nth(h.degree() - 1))


def _sqrt_mod(beta: TowerPoly, h: TowerPoly) -> Optional[TowerPoly]:
    """A residue class ``s`` with ``s**2 == beta`` modulo the irreducible
    monic ``h`` (a square root in ``QQ(c)``, ``c`` a root of ``h``),
    ``None`` when there is none; ``NotImplementedError`` when it is not
    decided (a residue field of degree 3 or more)."""
    x = h.gen
    beta = beta.rem(h)
    if beta.degree() <= 0:
        q = _rational(beta.nth(0))
        root = _rational_sqrt(q)
        if root is not None:
            return TowerPoly.ground(RationalFunction.from_fraction(root), x)
        if q == 0:
            return TowerPoly.zero(x)
        if h.degree() == 1:
            return None
        if h.degree() == 2:
            # QQ(c) == QQ(sqrt(disc)), sqrt(disc) == 2*c + h1 (h monic):
            # sqrt(q) is in QQ(c) iff q*disc is a rational square
            h1, h0 = _rational(h.nth(1)), _rational(h.nth(0))
            disc = h1*h1 - 4*h0
            root = _rational_sqrt(q*disc)
            if root is None:
                return None
            w = TowerPoly.from_list([RationalFunction.from_int(2), RationalFunction.from_fraction(h1)], x)
            return w.invert(h).mul_ground(RationalFunction.from_fraction(root)).rem(h)
        raise NotImplementedError("riccati: a square root in a residue field of degree %d" % h.degree())
    # beta not rational: its norm (the resultant with the monic h, up to
    # the sign) is the square of the norm of a square root
    q = _rational(h.resultant(beta))
    if _rational_sqrt(q) is None and _rational_sqrt(-q) is None:
        return None
    raise NotImplementedError("riccati: a square root of an irrational element of a residue field")


# ---------------------------------------------------------------------
# power series over QQ

def _series(num: Sequence[Fraction], den: Sequence[Fraction], n: int) -> list[Fraction]:
    """The first ``n`` coefficients of ``num/den`` (ascending lists,
    ``den[0] != 0``)."""
    result: list[Fraction] = []
    for k in range(n):
        value = num[k] if k < len(num) else Fraction(0)
        for j in range(1, min(k, len(den) - 1) + 1):
            value -= den[j]*result[k - j]
        result.append(value/den[0])
    return result


def _series_sqrt(g: Sequence[Fraction]) -> Optional[list[Fraction]]:
    """The square root of a power series with a rational square as its
    constant term (the positive root), as many terms as ``g``; ``None``
    when the constant term is not a rational square."""
    root = _rational_sqrt(g[0])
    if root is None or root == 0:
        return None
    s = [root]
    for k in range(1, len(g)):
        value = g[k] - sum((s[j]*s[k - j] for j in range(1, k)), Fraction(0))
        s.append(value/(2*root))
    return s


def _ascending_at(p: TowerPoly, c: Fraction) -> list[Fraction]:
    """The coefficients of ``p(c + tau)`` in increasing powers of ``tau``."""
    coefficients = _dense(p)
    result: list[Fraction] = []
    # repeated synthetic division by (x - c)
    current = coefficients
    while current:
        quotient: list[Fraction] = []
        acc = Fraction(0)
        for a in current:
            acc = acc*c + a
            quotient.append(acc)
        result.append(quotient.pop())
        current = quotient
    return result


# ---------------------------------------------------------------------
# the local data

#: an option at a pole orbit: (the polar part of higher order, the residue
#: class rho modulo h, the trace of rho)
_Option = tuple[RationalFunction, TowerPoly, Fraction]


def _case1_options(h: TowerPoly, m: int, num: TowerPoly, den: TowerPoly, x: Symbol) -> Optional[list[_Option]]:
    """Kovacic's case 1 data at the roots of the irreducible ``h`` of
    multiplicity ``m`` in the denominator of ``r == num/den``, as options
    for an ``omega`` in ``QQ(x)``; ``None`` when no rational ``omega``
    exists (an odd order 3 or more, or a square root outside ``QQ(c)``)."""
    if m == 1:
        one = TowerPoly.one(x)
        return [(_ZERO, one, Fraction(h.degree()))]
    if m == 2:
        rest = den.exquo(h**2)
        b = (num*(rest*h.diff()**2).invert(h)).rem(h)
        s = _sqrt_mod(b.mul_ground(4) + TowerPoly.one(x), h)
        if s is None:
            return None
        half = RationalFunction.from_fraction(Fraction(1, 2))
        options: list[_Option] = []
        for sign in ((1, -1) if not s.is_zero else (1,)):
            rho = (TowerPoly.one(x) + s.mul_ground(sign)).mul_ground(half)
            options.append((_ZERO, rho, _trace(rho, h)))
        return options
    if m % 2:
        return None
    if h.degree() != 1:
        raise NotImplementedError("riccati: a pole of order %d at the roots of %s" % (m, h.as_expr()))
    nu = m//2
    c = -_rational(h.nth(0))
    rest = den.exquo(h**m)
    g = _series(_ascending_at(num, c), _ascending_at(rest, c), nu)
    sq = _series_sqrt(g)
    if sq is None:
        return None
    tau = RationalFunction.generator(x) - RationalFunction.from_fraction(c)
    polar = _ZERO
    for k in range(nu - 1):
        polar = polar + RationalFunction.from_fraction(sq[k])/tau**(nu - k)
    # b == 2*sq[0]*sq[nu - 1] is the coefficient of tau**(-nu - 1) in r -
    # [sqrt(r)]_c**2, a == sq[0]
    ratio = 2*sq[nu - 1]
    options = []
    for sign in (1, -1):
        alpha = (sign*ratio + nu)/2
        options.append((polar*sign, TowerPoly.ground(RationalFunction.from_fraction(alpha), x), alpha))
    return options


def _infinity_case1(num: TowerPoly, den: TowerPoly, x: Symbol) -> Optional[list[tuple[RationalFunction, Fraction]]]:
    """Kovacic's case 1 data at infinity: ``(s*[sqrt(r)]_oo, alpha_oo^s)``
    for the signs, ``None`` when no rational ``omega`` exists."""
    o = den.degree() - num.degree()
    if o > 2:
        return [(_ZERO, Fraction(0)), (_ZERO, Fraction(1))]
    if o == 2:
        b = _rational(num.LC())/_rational(den.LC())
        s = _rational_sqrt(1 + 4*b)
        if s is None:
            return None
        return [(_ZERO, (1 + s)/2)] + ([(_ZERO, (1 - s)/2)] if s else [])
    if o % 2:
        return None
    nu = -o//2
    # r(1/tau) == tau**(-2*nu)*g(tau): the coefficients of num and den from
    # the highest degree are those of the series in tau
    g = _series(_dense(num), _dense(den), nu + 2)
    sq = _series_sqrt(g)
    if sq is None:
        return None
    X = RationalFunction.generator(x)
    polar = _ZERO
    for k in range(nu + 1):
        polar = polar + RationalFunction.from_fraction(sq[k])*X**(nu - k)
    # b == 2*sq[0]*sq[nu + 1] is the coefficient of x**(nu - 1) in r -
    # [sqrt(r)]_oo**2, a == sq[0]
    ratio = 2*sq[nu + 1]
    return [(polar*sign, (sign*ratio - nu)/2) for sign in (1, -1)]


def _polynomial_solutions(ops: Sequence[RationalFunction], d: int, x: Symbol) -> list[TowerPoly]:
    """A basis of the polynomial solutions of degree at most ``d`` of
    ``Sum(ops[l]*P^(l)) == 0``."""
    from .ratsols import apply_operator
    X = RationalFunction.generator(x)
    images = [apply_operator(ops, X**j, x) for j in range(d + 1)]
    den = TowerPoly.one(x)
    for e in images:
        if e:
            den = den.lcm(_fraction(e, x)[1])
    polys: list[TowerPoly] = []
    for e in images:
        if not e:
            polys.append(TowerPoly.zero(x))
            continue
        a, b = _fraction(e, x)
        polys.append(a*den.exquo(b))
    top = max((p.degree() for p in polys if not p.is_zero), default=-1)
    if top < 0:
        return [TowerPoly.monomial(x, j) for j in range(d + 1)]
    rows = [[p.nth(k) for p in polys] for k in range(top + 1)]
    basis: list[TowerPoly] = []
    for v in FieldMatrix.from_rows(rows, d + 1).nullspace():
        basis.append(TowerPoly.from_list([v[j, 0] for j in range(d, -1, -1)], x))
    return basis


def _log_derivative(P: TowerPoly) -> RationalFunction:
    return P.diff().as_element()/P.as_element()


class _Normal:
    """``r == num/den`` (``den`` monic) and its factorization."""

    def __init__(self, r: RationalFunction, x: Symbol) -> None:
        self.r: Final[RationalFunction] = r
        self.x: Final[Symbol] = x
        num, den = _fraction(r, x)
        for p in (num, den):
            for coefficient in p.all_coeffs():
                if coefficient.as_fraction() is None:
                    raise NotImplementedError("riccati: %s is not in QQ(x)" % (r,))
        self.num: Final[TowerPoly] = num
        self.den: Final[TowerPoly] = den
        self.factors: Final[list[tuple[TowerPoly, int]]] = _factor(den, x) if den.degree() > 0 else []


def rational_riccati_solutions(r: RationalFunction, x: Symbol) -> list[RationalFunction]:
    """
    All the solutions ``omega`` in ``QQ(x)`` of ``omega' + omega**2 == r``
    (``r`` in ``QQ(x)``, nonzero): Kovacic's case 1 over ``QQ`` (module
    docstring). ``NotImplementedError`` when the polynomial solutions of a
    step form a space of dimension 2 or more (then every solution of the
    Riccati equation is algebraic) and in the undecided cases of the
    module docstring.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.riccati import rational_riccati_solutions
    >>> x = symbols('x')
    >>> rational_riccati_solutions(RationalFunction.from_expr(x**2 - 1), x)   # exp(-x**2/2)
    [-x]
    >>> rational_riccati_solutions(RationalFunction.from_expr(x**2), x)      # Weber's equation
    []

    ``r == 2/x**2`` has the solutions ``x**2`` and ``1/x`` of ``z'' ==
    r*z``, and every ``omega`` is rational: refused (no monomial has this
    Riccati equation).

    >>> rational_riccati_solutions(RationalFunction.from_expr(2/x**2), x)
    Traceback (most recent call last):
    ...
    NotImplementedError: riccati: omega' + omega**2 == 2/x**2 has infinitely many rational solutions: every solution is algebraic
    """
    return _case1(_Normal(r, x))


def _case1(N: _Normal) -> list[RationalFunction]:
    x, r = N.x, N.r
    if r.is_zero:
        raise NotImplementedError("riccati: omega' + omega**2 == 0 has the solutions 1/(x + c) for every c")
    at_infinity = _infinity_case1(N.num, N.den, x)
    if at_infinity is None:
        return []
    orbits: list[tuple[TowerPoly, list[_Option]]] = []
    for h, m in N.factors:
        options = _case1_options(h, m, N.num, N.den, x)
        if options is None:
            return []
        orbits.append((h, options))
    found: list[RationalFunction] = []
    for choice in cartesian(*[options for _, options in orbits]):
        for polar_oo, alpha_oo in at_infinity:
            d = alpha_oo - sum((option[2] for option in choice), Fraction(0))
            if d.denominator != 1 or d < 0:
                continue
            omega0 = polar_oo
            for (h, _), (polar, rho, _) in zip(orbits, choice):
                R = (rho*h.diff()).rem(h)
                omega0 = omega0 + polar + R.as_element()/h.as_element()
            ops = [omega0.diff(x) + omega0*omega0 - r, omega0*2, _ONE]
            basis = _polynomial_solutions(ops, int(d), x)
            if len(basis) > 1:
                raise NotImplementedError("riccati: omega' + omega**2 == %s has infinitely many rational "
                                          "solutions: every solution is algebraic" % (r,))
            for P in basis:
                omega = omega0 + _log_derivative(P)
                if not (omega.diff(x) + omega*omega - r).is_zero:
                    raise RuntimeError("riccati: Kovacic's step 3 gave a wrong solution %s" % (omega,))
                if omega not in found:
                    found.append(omega)
    return found


def _case2_set(h: TowerPoly, m: int, num: TowerPoly, den: TowerPoly) -> list[int]:
    """Kovacic's set ``E_c`` of case 2 at the roots of ``h`` (the same at
    conjugate roots for a ``phi`` in ``QQ(x)``)."""
    if m == 1:
        return [4]
    if m > 2:
        return [m]
    rest = den.exquo(h**2)
    b = (num*(rest*h.diff()**2).invert(h)).rem(h)
    if b.degree() > 0:
        # 2 +- 2*sqrt(1 + 4*b(c)) is never an integer for b(c) irrational
        return [2]
    return _integers_from(_rational(b.nth(0)))


def _integers_from(b: Fraction) -> list[int]:
    """``{2 + k*sqrt(1 + 4*b) : k == 0, +-2}`` intersected with the
    integers."""
    found = [2]
    s = _rational_sqrt(1 + 4*b)
    if s is not None and (2*s).denominator == 1:
        for k in (2, -2):
            e = 2 + k*s
            if e.denominator == 1 and int(e) not in found:
                found.append(int(e))
    return found


def symmetric_square_solutions(r: RationalFunction, x: Symbol) -> list[RationalFunction]:
    """
    The ``phi`` in ``QQ(x)`` of Kovacic's case 2 for ``z'' == r*z``:
    ``exp(Integral(phi))`` solves ``Y''' - 4*r*Y' - 2*r'*Y == 0`` with
    ``phi == theta + P'/P``, ``theta`` from Kovacic's sets of integers
    (module docstring). The pairs of solutions of degree 2 of the Riccati
    equation are among the roots of ``omega**2 - phi*omega + (phi'/2 +
    phi**2/2 - r)``. ``NotImplementedError`` when a polynomial step has a
    space of solutions of dimension 2 or more.

    >>> from sympy_extras.core import symbols, Rational
    >>> from sympy_extras.integrals.risch.tower import RationalFunction
    >>> from sympy_extras.integrals.risch.riccati import symmetric_square_solutions
    >>> x = symbols('x')
    >>> symmetric_square_solutions(RationalFunction.from_expr(1/(4*x) - Rational(3, 16)/x**2), x)
    [1/(2*x)]
    """
    return _case2(_Normal(r, x))


def _case2(N: _Normal) -> list[RationalFunction]:
    x, r = N.x, N.r
    o = N.den.degree() - N.num.degree()
    if o > 2:
        E_oo = [0, 2, 4]
    elif o == 2:
        E_oo = _integers_from(_rational(N.num.LC())/_rational(N.den.LC()))
    else:
        E_oo = [o]
    sets = [_case2_set(h, m, N.num, N.den) for h, m in N.factors]
    found: list[RationalFunction] = []
    dr = r.diff(x)
    for e_oo in E_oo:
        for family in cartesian(*sets):
            d2 = e_oo - sum(e*h.degree() for e, (h, _) in zip(family, N.factors))
            if d2 < 0 or d2 % 2:
                continue
            theta = _ZERO
            for e, (h, _) in zip(family, N.factors):
                theta = theta + RationalFunction.from_fraction(Fraction(e, 2))*_log_derivative(h)
            dtheta = theta.diff(x)
            ops = [dtheta.diff(x) + theta*dtheta*3 + theta*theta*theta - r*theta*4 - dr*2,
                   theta*theta*3 + dtheta*3 - r*4, theta*3, _ONE]
            basis = _polynomial_solutions(ops, d2//2, x)
            if len(basis) > 1:
                raise NotImplementedError("riccati: the symmetric square of z'' == %s*z has a space of "
                                          "hyperexponential solutions of dimension %d" % (r, len(basis)))
            for P in basis:
                phi = theta + _log_derivative(P)
                dphi = phi.diff(x)
                if not (dphi.diff(x) + phi*dphi*3 + phi*phi*phi - r*phi*4 - dr*2).is_zero:
                    raise RuntimeError("riccati: Kovacic's case 2 gave a wrong phi %s" % (phi,))
                if phi not in found:
                    found.append(phi)
    return found


def _square_up_to_constant(e: RationalFunction, x: Symbol) -> Optional[tuple[Fraction, RationalFunction]]:
    """``(q, g)`` with ``e == q*g**2``, ``q`` rational and ``g`` in
    ``QQ(x)``, or ``None`` when ``e`` is not of this form."""
    num, den = _fraction(e, x)
    M = num*den
    lc = _rational(M.LC())
    G = TowerPoly.one(x)
    for f, k in M.monic().sqf_list()[1]:
        if f.degree() <= 0:
            continue
        if k % 2:
            return None
        G = G*f**(k//2)
    return lc, G.as_element()/den.as_element()


#: the answers of riccati_specials(), by tower
_CACHE: dict[tuple[tuple[TowerPoly, ...], tuple[Symbol, ...]], tuple[list[RationalFunction], Optional[TowerPoly]]] = {}


def riccati_specials(DE: DifferentialExtension) -> RiccatiSpecials:
    """
    The special irreducible polynomials of the Riccati monomial ``DE.t``
    (``Dt == a*t**2 + b*t + c``) over ``k == QQ(x)`` (the first monomial
    above ``QQ(x)``), decided by Kovacic's cases 1 and 2 (module
    docstring): the points ``alpha`` of the special polynomials ``t -
    alpha`` (in ``k``, or two of them conjugate over ``QQ(sqrt(d))``, with
    ``sqrt(d)``), and the special polynomial of degree 2 whose roots are
    conjugate over ``Qbar(x)``, if any. ``NotImplementedError`` in the
    cases the module docstring lists. The special polynomials of degree
    one are of the first kind when there are two of them (``(t -
    alpha1)/(t - alpha2)`` is then a hyperexponential monomial), and so is
    the quadratic one (over the field of its roots its factors are two such
    points).
    """
    from .specials import _in_t, is_base_level, riccati_normal_form
    d = _in_t(DE.d, DE)
    if d.degree() != 2 or not is_base_level(DE):
        raise ValueError("riccati_specials() needs a Riccati monomial over QQ(x), not Dt == %s" % (d,))
    top = len(DE.T) + DE.level
    key = (tuple(DE.D[:top + 1]), tuple(DE.T[:top + 1]))
    if key in _CACHE:
        cached_points, cached_quadratic = _CACHE[key]
        return RiccatiSpecials(list(cached_points), cached_quadratic)
    x = DE.T[0]
    a, b = d.nth(2), d.nth(1)
    p0 = -(b + a.diff(x)/a)
    N = _Normal(riccati_normal_form(DE), x)
    half_p0 = p0/2
    points: list[RationalFunction] = []
    quadratic: Optional[TowerPoly] = None
    omegas = _case1(N)
    if len(omegas) > 2:
        raise NotImplementedError("riccati: more than two rational solutions: Dt == %s does not define a "
                                  "monomial" % (d.as_expr(),))
    if omegas:
        points = [(half_p0 - omega)/a for omega in omegas]
    else:
        phis = _case2(N)
        if len(phis) > 1:
            raise NotImplementedError("riccati: more than one pair of algebraic solutions: Dt == %s does not "
                                      "define a monomial" % (d.as_expr(),))
        if phis:
            phi = phis[0]
            r = N.r
            delta = r*4 - phi.diff(x)*2 - phi*phi
            split = _square_up_to_constant(delta, x)
            if delta.is_zero or (split is not None and _rational_sqrt(split[0]) is not None):
                raise RuntimeError("riccati: case 2 gave a pair of rational solutions which case 1 missed")
            if split is not None:
                q, g = split
                root = _sqrt_element(q)*g
                points = [(half_p0 - (phi + root*sign)/2)/a for sign in (-1, 1)]
            else:
                t = DE.t
                product = phi.diff(x)/2 + phi*phi/2 - r
                S = (p0 - phi)/a
                Pr = (half_p0*half_p0 - half_p0*phi + product)/(a*a)
                quadratic = TowerPoly.from_list([_ONE, -S, Pr], t)
    _check(points, quadratic, DE)
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = (points, quadratic)
    return RiccatiSpecials(list(points), quadratic)


def _check(points: Sequence[RationalFunction], quadratic: Optional[TowerPoly], DE: DifferentialExtension
           ) -> None:
    """Every polynomial found is special (``p | Dp``)."""
    from .risch import derivation
    t = DE.t
    polys = [TowerPoly.from_list([_ONE, -alpha], t) for alpha in points]
    if quadratic is not None:
        polys.append(quadratic)
    for p in polys:
        if not derivation(p, DE).rem(p).is_zero:
            raise RuntimeError("riccati: %s is not a special polynomial of %s" % (p, t))


# ---------------------------------------------------------------------
# the cancellation order at the special polynomial of degree 2

#: the constraint of one place on ``m``: ``None`` for every ``m``, else the
#: only rational value allowed (``[]`` when none is)
_Constraint = Optional[list[Fraction]]


def _order(F: RationalFunction, h: TowerPoly, x: Symbol) -> Optional[int]:
    """The order of ``F`` (in ``QQ(x)``) at the roots of the irreducible
    ``h`` (in ``x``), ``None`` for ``F == 0``."""
    if F.is_zero:
        return None
    num, den = _fraction(F, x)

    def multiplicity(p: TowerPoly) -> int:
        k = 0
        while True:
            q, r = p.div(h)
            if not r.is_zero:
                return k
            p, k = q, k + 1
    return multiplicity(num) - multiplicity(den)


def _local_constraint(f1: RationalFunction, s1: RationalFunction, h: TowerPoly, bound: int, x: Symbol
                      ) -> _Constraint:
    """The rational ``m`` with ``ord_h(f1 - m*s1) >= bound``: ``None`` when
    every ``m`` has it, else the list of the one value, or ``[]``."""
    o1, o2 = _order(f1, h, x), _order(s1, h, x)
    if (o1 is None or o1 >= bound) and (o2 is None or o2 >= bound):
        return None
    n1, d1 = _fraction(f1, x)
    n2, d2 = _fraction(s1, x)
    E = bound
    for d in (d1, d2):
        k = _order(d.as_element(), h, x)
        E += k if k is not None else 0
    if E <= 0:
        return None
    modulus = h**E
    U = (n1*d2).rem(modulus)
    V = (n2*d1).rem(modulus)
    if V.is_zero:
        return None if U.is_zero else []
    if U.is_zero:
        return [Fraction(0)]
    if U.degree() != V.degree():
        return []
    m = U.LC()/V.LC()
    if not (U - V.mul_ground(m)).is_zero:
        return []
    return [_rational(m)]


def quadratic_cancellation_order(f: TowerPoly, p: TowerPoly, DE: DifferentialExtension) -> Optional[int]:
    """
    For the special polynomial ``p`` of degree 2 of a Riccati monomial over
    ``QQ(x)`` whose roots ``theta1``, ``theta2`` are of degree 2 over
    ``Qbar(x)`` (:func:`riccati_specials`) and ``f`` in ``k[t]`` read
    modulo ``p``: the only integer ``m`` for which ``f - m*s``, ``s == (Dp/p)
    mod p``, can be a logarithmic derivative in the residue field ``K ==
    k[t]/(p) == k(theta1)``, or ``None`` when there is none (the order of
    cancellation at ``p`` in the Risch differential equation, see
    :func:`~.specials.special_orders`). ``NotImplementedError`` when the
    necessary condition below does not determine it.

    The conjugation ``theta1 -> theta2`` of ``K`` over ``k`` maps a
    logarithmic derivative ``Dz/z`` to one, so the difference of the
    values at ``theta1`` and ``theta2``, ``(f1 - m*s1)*eps`` (``f == f0 +
    f1*t``, ``s == s0 + s1*t`` modulo ``p``, ``eps == theta1 - theta2``,
    ``eps**2 == disc(p)``), is the logarithmic derivative of ``z/z'`` in
    ``K``. On the curve of ``K`` a logarithmic derivative ``Dz/z ==
    (dz/z)/dx`` has the order ``-e`` at least at a place of ramification
    ``e`` over a finite point and ``e`` at least over infinity; with
    ``v(eps) == e*ord(disc(p))/2`` this asks ``ord(f1 - m*s1) >= -1 -
    ord(disc(p))/2`` at every finite point and ``>= 1 - ord(disc(p))/2`` at
    infinity: at a place where ``f1`` and ``s1`` do not both satisfy it, it
    allows one value of ``m`` at most. A candidate is a bound only (the
    condition is necessary), as in :func:`~.specials.cancellation_degree`.
    """
    from .risch import derivation
    x = DE.T[0]
    p = p.monic()
    s = derivation(p, DE).exquo(p).rem(p)
    f = f.rem(p)
    f1, s1 = f.nth(1), s.nth(1)
    disc = p.nth(1)*p.nth(1) - p.nth(2)*p.nth(0)*4
    for e in (f1, s1, disc):
        for part in _fraction(e, x):
            _dense(part)        # NotImplementedError outside QQ(x)
    constraints: list[_Constraint] = []
    points: list[TowerPoly] = []
    for e in (f1, s1, disc):
        if e.is_zero:
            continue
        for part in _fraction(e, x):
            if part.degree() > 0:
                for h, _ in _factor(part, x):
                    if h not in points:
                        points.append(h)
    for h in points:
        od = _order(disc, h, x)
        bound = -1 - ((od if od is not None else 0) // 2)    # the ceiling of -1 - od/2
        constraints.append(_local_constraint(f1, s1, h, bound, x))
    # infinity: x -> 1/x, the point 0
    X = RationalFunction.generator(x)
    inverse = _ONE/X
    o_inf = _order(disc.subs(x, inverse), TowerPoly.monomial(x, 1), x)
    bound = 1 - ((o_inf if o_inf is not None else 0) // 2)
    constraints.append(_local_constraint(f1.subs(x, inverse), s1.subs(x, inverse), TowerPoly.monomial(x, 1),
                                         bound, x))
    value: Optional[Fraction] = None
    for c in constraints:
        if c is None:
            continue
        if not c:
            return None
        if value is None:
            value = c[0]
        elif value != c[0]:
            return None
    if value is None:
        raise NotImplementedError("riccati: the order of cancellation at the special polynomial %s is not "
                                  "determined" % (p.as_expr(),))
    if value.denominator != 1:
        return None
    return value.numerator
