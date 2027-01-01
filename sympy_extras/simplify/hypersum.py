"""Closed forms of generalised hypergeometric functions at special
arguments: the classical summation theorems and their contiguous
versions.

A summation theorem gives the value of a family of functions
``hyper(ap, bq, z0)`` at one argument ``z0`` in closed form:

- Gauss (DLMF 15.4.20), ``2F1(a, b; c; 1)``;
- Kummer (DLMF 15.4.26), ``2F1(a, b; 1 + a - b; -1)``;
- Gauss's second theorem (DLMF 15.4.28), ``2F1(a, b; (a + b + 1)/2;
  1/2)``, its contiguous companion (DLMF 15.4.29) and Bailey's theorem
  (DLMF 15.4.30), ``2F1(a, 1 - a; c; 1/2)``;
- the values at ``-1/3`` and ``1/9`` of the cubic transformations (DLMF
  15.4.31, 15.4.32) and those at ``exp(I*pi/3)`` (DLMF 15.4.33, 15.4.34);
- Pfaff–Saalschütz (DLMF 16.4.3), Dixon (16.4.4, its terminating form
  16.4.5), Watson (16.4.6), Whipple (16.4.7, its terminating form
  Džrbasjan's 16.4.8) for ``3F2`` at 1, and Rogers–Dougall (16.4.9) for
  the very well-poised ``5F4`` at 1.

For ``2F1`` the transformations of Euler and Pfaff (DLMF 15.8.1) carry
a function at ``z0`` to one at ``z0`` or ``z0/(z0 - 1)`` (``-1`` and
``1/2`` are exchanged, ``-1/3`` goes to ``1/4`` and ``1/9`` to
``-1/8``), whose parameters may fit another theorem.

**Contiguous versions.** A function whose parameters differ by integers
from those of a theorem (``2F1(a, b; 2 + a - b; -1)``, Dixon's ``3F2``
with a lower parameter raised by one) is reached by the shift operators
of :mod:`sympy_extras.simplify.hyperexpand`: with ``r = max(p, q + 1)``
the order of the differential equation, every function of the lattice
of the parameters is ``C(z)*B`` for the basis ``B = (F, theta*F, ...,
theta**(r - 1)*F)`` of a point ``F`` of the lattice, ``C`` a row of
rational functions of ``z``. Writing the target and ``r`` points of the
theorem in the lattice (the origin among them) in this basis, the target
is ``w(z)*(F_1, ..., F_r)`` with ``w = C_target*K**(-1)``, ``K`` the
matrix of the rows of the points, and its value at ``z0`` is
``w(z0)*(V_1, ..., V_r)`` with the values ``V_i`` of the theorem. At
``z0 = 1``, a singular point of the equation of ``3F2``, the identity
holds inside the unit disc and the value is its limit at 1 (Abel's
theorem): the points are taken with an excess ``sum(bq) - sum(ap)`` at
least that of the target, so that their series converge where the
target's does, and ``w`` must be finite at 1.

**Special values.** A few ``3F2`` at 1 with half-integer parameters
have values which are not products of gamma functions (Catalan's
constant, ``log(2)``); they are a table of their own (:func:`special_constants`),
matched as they are (no contiguous versions):

- ``3F2(1/2, 1/2, 1/2; 1, 3/2; 1) = 4*Catalan/pi``, the integral of
  the complete elliptic integral ``K(k)`` of modulus ``k`` over ``(0, 1)``,
  which is ``2*Catalan`` [GR]_ 6.141.1, termwise;
- ``3F2(1/2, 1, 1; 3/2, 3/2; 1) = 2*Catalan``, its image by Thomae's
  transformation (DLMF 16.4.11) and the integral of ``x/sin(x)`` over
  ``(0, pi/2)`` [GR]_ 3.747.1;
- ``3F2(1/2, 1/2, 1/2; 3/2, 3/2; 1) = pi*log(2)/2``, the integral of
  ``asin(x)/x`` over ``(0, 1)`` [GR]_ 4.521.1, termwise.

Every value returned is the value of the series where it converges and
its analytic continuation (the principal branch, cut along ``[1, oo)``)
elsewhere; for symbolic parameters the closed form is the generic one,
as Gauss's formula is (at the isolated values of the parameters where a
gamma function of the formula has a pole while the function is finite,
the formula is undefined and ``hyper`` stays).

References
==========

.. [DLMF] NIST Digital Library of Mathematical Functions, sections 15.4,
   15.8 and 16.4, https://dlmf.nist.gov/15.4, https://dlmf.nist.gov/16.4.
.. [Bailey] W. N. Bailey, *Generalized hypergeometric series*, Cambridge
   University Press, 1935, chapters 2 and 3.
.. [GR] I. S. Gradshteyn, I. M. Ryzhik, *Table of Integrals, Series, and
   Products*, 7th edition, Academic Press, 2007.
.. [Wilson] J. A. Wilson, Three-term contiguous relations and some new
   orthogonal polynomials, in *Padé and rational approximation*,
   Academic Press, 1977 (the contiguity of ``3F2(1)``).

Examples
========

>>> from sympy_extras.core import Rational, Symbol
>>> from sympy_extras.simplify.hypersum import special_value
>>> a, b = Symbol('a'), Symbol('b')
>>> special_value([a, b], [1 + a - b], Rational(-1))
sqrt(pi)*gamma(a - b + 1)/(2**a*gamma(a/2 + 1/2)*gamma(a/2 - b + 1))
>>> special_value([Rational(1, 2), Rational(1, 3), Rational(1, 4)], [Rational(7, 6), Rational(5, 4)], Rational(1))
2**(2/3)*gamma(1/4)**2*gamma(1/3)/(48*gamma(11/12)**2)

The first is Kummer's theorem, the second Dixon's.
"""
from __future__ import annotations

from itertools import combinations, permutations, product
from typing import Final, Optional, Sequence

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.numbers import (ComplexInfinity, I, Infinity, Integer, NaN, NegativeInfinity,
                                       Rational, pi)
from sympy_extras.core.power import sqrt
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.matrices.dense import ExprMatrix

__all__ = ['special_constants', 'special_value', 'summation_theorems']

ZERO: Final = Integer(0)
ONE: Final = Integer(1)
HALF: Final = Rational(1, 2)

Values = dict[Basic, Basic]


class _Theorem:
    """A closed form ``value`` of ``hyper(ap, bq, z0)``, the parameters
    written in ``symbols``. ``pins`` are the indices, in ``ap + bq``, of
    parameters which are linear in one symbol each (in the order of the
    symbols): they fix the symbols for a given function. The symbols of
    ``fixed`` (the ``n`` of a terminating series, a nonnegative integer)
    are not shifted to find contiguous points."""

    __slots__ = ('name', 'z0', 'symbols', 'ap', 'bq', 'value', 'pins', 'fixed')

    def __init__(self, name: str, z0: ExprLike, symbols: Sequence[Dummy], ap: Sequence[ExprLike],
                 bq: Sequence[ExprLike], value: ExprLike, pins: Sequence[int],
                 fixed: Sequence[Dummy] = ()) -> None:
        self.name: Final[str] = name
        self.z0: Final[Expr] = to_expr(z0)
        self.symbols: Final[tuple[Dummy, ...]] = tuple(symbols)
        self.ap: Final[tuple[Expr, ...]] = tuple(to_expr(a) for a in ap)
        self.bq: Final[tuple[Expr, ...]] = tuple(to_expr(b) for b in bq)
        self.value: Final[Expr] = to_expr(value)
        self.pins: Final[tuple[int, ...]] = tuple(pins)
        self.fixed: Final[tuple[Dummy, ...]] = tuple(fixed)

    def __repr__(self) -> str:
        return '<%s at %s>' % (self.name, self.z0)

    @property
    def slots(self) -> tuple[Expr, ...]:
        return self.ap + self.bq


_theorems: Optional[list[_Theorem]] = None


def summation_theorems() -> list[_Theorem]:
    """The table of the summation theorems (DLMF 15.4, 16.4), built once.

    >>> from sympy_extras.simplify.hypersum import summation_theorems
    >>> [t.name for t in summation_theorems()][:3]
    ['Gauss', 'Kummer', 'Gauss second']
    """
    global _theorems
    if _theorems is None:
        _theorems = _build_theorems()
    return _theorems


def _build_theorems() -> list[_Theorem]:
    from sympy_extras.functions.combinatorial.factorials import rf
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.special.gamma_functions import gamma
    a, b, c, d = (Dummy(s) for s in 'abcd')
    nn = Dummy('n', integer=True, nonnegative=True)
    third = Rational(1, 3)
    t: list[_Theorem] = [
        # DLMF 15.4.20
        _Theorem('Gauss', 1, (a, b, c), (a, b), (c,), gamma(c)*gamma(c - a - b)/(gamma(c - a)*gamma(c - b)),
                 (0, 1, 2)),
        # DLMF 15.4.26
        _Theorem('Kummer', -1, (a, b), (a, b), (1 + a - b,),
                 gamma(1 + a - b)*gamma(a/2 + 1)/(gamma(a + 1)*gamma(a/2 - b + 1)), (0, 1)),
        # DLMF 15.4.28
        _Theorem('Gauss second', HALF, (a, b), (a, b), ((a + b + 1)/2,),
                 sqrt(pi)*gamma((a + b + 1)/2)/(gamma((a + 1)/2)*gamma((b + 1)/2)), (0, 1)),
        # DLMF 15.4.29
        _Theorem('Gauss second contiguous', HALF, (a, b), (a, b), ((a + b)/2 + 1,),
                 2*sqrt(pi)*gamma((a + b)/2 + 1)/(a - b)
                 * (1/(gamma(a/2)*gamma((b + 1)/2)) - 1/(gamma((a + 1)/2)*gamma(b/2))), (0, 1)),
        # DLMF 15.4.30
        _Theorem('Bailey', HALF, (a, c), (a, 1 - a), (c,),
                 2**(1 - c)*sqrt(pi)*gamma(c)/(gamma((a + c)/2)*gamma((c - a + 1)/2)), (0, 2)),
        # DLMF 15.4.30 after Pfaff's transformation 15.8.1 (z/(z - 1) = 1/2 at z = -1)
        _Theorem('Bailey-Pfaff', -1, (a, c), (a, c + a - 1), (c,),
                 2**(1 - a - c)*sqrt(pi)*gamma(c)/(gamma((a + c)/2)*gamma((c - a + 1)/2)), (0, 2)),
        # DLMF 15.4.31
        _Theorem('cubic -1/3', -third, (a,), (a, a + HALF), (Rational(3, 2) - 2*a,),
                 Rational(8, 9)**(-2*a)*gamma(Rational(4, 3))*gamma(Rational(3, 2) - 2*a)
                 / (gamma(Rational(3, 2))*gamma(Rational(4, 3) - 2*a)), (0,)),
        # DLMF 15.4.32
        _Theorem('cubic 1/9', Rational(1, 9), (a,), (a, a + HALF), (Rational(5, 6) + 2*a/3,),
                 sqrt(pi)*Rational(3, 4)**a*gamma(Rational(5, 6) + 2*a/3)
                 / (gamma(HALF + a/3)*gamma(Rational(5, 6) + a/3)), (0,)),
        # DLMF 15.4.33
        _Theorem('cubic exp(I*pi/3)', exp(I*pi/3), (a,), (3*a, third + a), (Rational(2, 3) + 2*a,),
                 sqrt(pi)*exp(I*pi*a/2)*Rational(16, 27)**((3*a + 1)/6)*gamma(Rational(5, 6) + a)
                 / (gamma(Rational(2, 3) + a)*gamma(Rational(2, 3))), (1,)),
        # DLMF 15.4.34
        _Theorem('cubic exp(I*pi/3) second', exp(I*pi/3), (a,), (3*a, a), (2*a,),
                 sqrt(pi)*exp(I*pi*a/2)*2**(2*a)*gamma(HALF + a)/3**((3*a + 1)/2)
                 * (1/(gamma(third + a)*gamma(Rational(2, 3))) + 1/(gamma(Rational(2, 3) + a)*gamma(third))), (1,)),
        # DLMF 16.4.4
        _Theorem('Dixon', 1, (a, b, c), (a, b, c), (a - b + 1, a - c + 1),
                 gamma(a/2 + 1)*gamma(a - b + 1)*gamma(a - c + 1)*gamma(a/2 - b - c + 1)
                 / (gamma(a + 1)*gamma(a/2 - b + 1)*gamma(a/2 - c + 1)*gamma(a - b - c + 1)), (0, 1, 2)),
        # DLMF 16.4.6
        _Theorem('Watson', 1, (a, b, c), (a, b, c), ((a + b + 1)/2, 2*c),
                 sqrt(pi)*gamma(c + HALF)*gamma((a + b + 1)/2)*gamma(c + (1 - a - b)/2)
                 / (gamma((a + 1)/2)*gamma((b + 1)/2)*gamma(c + (1 - a)/2)*gamma(c + (1 - b)/2)), (0, 1, 2)),
        # DLMF 16.4.6 again, b fixed by the lower parameter (a + b + 1)/2 (noon round, task SF): a function whose
        # a + b is shifted by an odd integer from a point of the first lattice, 3F2(a, b, c; (a + b)/2 + 1, 2*c; 1),
        # is in this one (hyper((-7/6, 3/2, 9/4), (1/6, 9/2), 1), b + 1 from Watson's b = 1/2, stayed)
        _Theorem('Watson', 1, (a, b, c), (a, b, c), ((a + b + 1)/2, 2*c),
                 sqrt(pi)*gamma(c + HALF)*gamma((a + b + 1)/2)*gamma(c + (1 - a - b)/2)
                 / (gamma((a + 1)/2)*gamma((b + 1)/2)*gamma(c + (1 - a)/2)*gamma(c + (1 - b)/2)), (0, 3, 2)),
        # DLMF 16.4.7
        _Theorem('Whipple', 1, (a, c, d), (a, 1 - a, c), (d, 2*c - d + 1),
                 pi*gamma(d)*gamma(2*c - d + 1)*2**(1 - 2*c)
                 / (gamma(c + (a - d + 1)/2)*gamma(c + 1 - (a + d)/2)*gamma((a + d)/2)*gamma((d - a + 1)/2)),
                 (0, 2, 3)),
        # DLMF 16.4.3
        _Theorem('Pfaff-Saalschutz', 1, (nn, a, b, c), (-nn, a, b), (c, 1 + a + b - c - nn),
                 rf(c - a, nn)*rf(c - b, nn)/(rf(c, nn)*rf(c - a - b, nn)), (0, 1, 2, 3), (nn,)),
        # DLMF 16.4.8
        _Theorem('Dzrbasjan', 1, (nn, a, d), (-nn, a, 1 - a), (d, 1 - d - 2*nn),
                 rf((a + d)/2, nn)*rf((d - a + 1)/2, nn)/(rf(d/2, nn)*rf((d + 1)/2, nn)), (0, 1, 3), (nn,)),
        # DLMF 16.4.9
        _Theorem('Rogers-Dougall', 1, (a, b, c, d), (a, a/2 + 1, b, c, d), (a/2, a - b + 1, a - c + 1, a - d + 1),
                 gamma(a - b + 1)*gamma(a - c + 1)*gamma(a - d + 1)*gamma(a - b - c - d + 1)
                 / (gamma(a + 1)*gamma(a - b - c + 1)*gamma(a - b - d + 1)*gamma(a - c - d + 1)), (0, 2, 3, 4)),
    ]
    return t


_constants: Optional[list[tuple[tuple[Expr, ...], tuple[Expr, ...], Expr]]] = None


def special_constants() -> list[tuple[tuple[Expr, ...], tuple[Expr, ...], Expr]]:
    """The table of the special values at 1 which are not products of
    gamma functions (module docstring): the upper and lower parameters,
    sorted, and the value.

    >>> from sympy_extras.simplify.hypersum import special_constants
    >>> special_constants()[0]
    ((1/2, 1/2, 1/2), (1, 3/2), 4*Catalan/pi)
    """
    global _constants
    if _constants is None:
        from sympy_extras.core.numbers import Catalan
        from sympy_extras.functions.elementary.exponential import log
        three_halves = Rational(3, 2)
        _constants = [
            # [GR] 6.141.1: the integral of K(k) over (0, 1) is 2*Catalan
            ((HALF, HALF, HALF), (ONE, three_halves), 4*Catalan/pi),
            # [GR] 3.747.1 (Thomae's transformation of the first)
            ((HALF, ONE, ONE), (three_halves, three_halves), 2*Catalan),
            # [GR] 4.521.1: the integral of asin(x)/x over (0, 1)
            ((HALF, HALF, HALF), (three_halves, three_halves), pi*log(Integer(2))/2),
        ]
        _constants = [(tuple(sorted(upper, key=default_sort_key)), tuple(sorted(lower, key=default_sort_key)), value)
                      for upper, lower, value in _constants]
    return _constants


def _is_infinite(e: Expr) -> bool:
    return e.has(ComplexInfinity, NaN, Infinity, NegativeInfinity)


def _integer(e: Expr) -> Optional[int]:
    e = expand(e)
    if isinstance(e, Integer):
        return e.p
    return None


def _solve_pin(slot: Expr, symbol: Dummy, target: Expr) -> Optional[Expr]:
    """The value of ``symbol`` for which ``slot`` (linear in it) is ``target``."""
    slot = expand(slot)
    coefficient = expand(slot.diff(symbol))
    if coefficient == 0 or coefficient.has(symbol):
        return None
    constant = expand(_xreplace(slot, {symbol: ZERO}))
    return expand((target - constant) / coefficient)


def _rule(values: dict[Dummy, Expr]) -> Values:
    """``values`` as a rule of ``xreplace``."""
    return {k: v for k, v in values.items()}


def _xreplace(e: Expr, rule: Values) -> Expr:
    r = e._xreplace_evaluated(rule)
    assert isinstance(r, Expr)
    return r


class _Match:
    """The values of the symbols of a theorem for a target, the slots of
    the target in the order of the theorem's and their integer offsets
    from the theorem's point."""

    __slots__ = ('theorem', 'values', 'target', 'offsets')

    def __init__(self, theorem: _Theorem, values: dict[Dummy, Expr], target: tuple[Expr, ...],
                 offsets: tuple[int, ...]) -> None:
        self.theorem: Final[_Theorem] = theorem
        self.values: Final[dict[Dummy, Expr]] = values
        self.target: Final[tuple[Expr, ...]] = target
        self.offsets: Final[tuple[int, ...]] = offsets


def _matches(theorem: _Theorem, ap: Sequence[Expr], bq: Sequence[Expr]) -> list[_Match]:
    """The ways the parameters fit the lattice of ``theorem``: for each
    order of ``ap`` and ``bq``, the symbols fixed by the pinned slots, the
    other slots at integer offsets."""
    if len(ap) != len(theorem.ap) or len(bq) != len(theorem.bq):
        return []
    found: list[_Match] = []
    seen: set[tuple[Expr, ...]] = set()
    slots = theorem.slots
    for pa in permutations(ap):
        for pb in permutations(bq):
            target = tuple(pa) + tuple(pb)
            if target in seen:
                continue
            seen.add(target)
            values: dict[Dummy, Expr] = {}
            ok = True
            for symbol, index in zip(theorem.symbols, theorem.pins):
                v = _solve_pin(_xreplace(slots[index], _rule(values)), symbol, target[index])
                if v is None:
                    ok = False
                    break
                values[symbol] = v
            if not ok:
                continue
            if any(s in theorem.fixed and not (v.is_integer is True and v.is_nonnegative is True)
                   for s, v in values.items()):
                continue
            offsets: list[int] = []
            for slot, t in zip(slots, target):
                k = _integer(t - _xreplace(slot, _rule(values)))
                if k is None:
                    ok = False
                    break
                offsets.append(k)
            if ok:
                found.append(_Match(theorem, values, target, tuple(offsets)))
    return found


class _Point:
    """A function of the theorem's family in the lattice of the target:
    its slots (in the order of the theorem's) and its value."""

    __slots__ = ('slots', 'value', 'distance')

    def __init__(self, slots: tuple[Expr, ...], value: Expr, distance: int) -> None:
        self.slots: Final[tuple[Expr, ...]] = slots
        self.value: Final[Expr] = value
        self.distance: Final[int] = distance


def _excess(ap: Sequence[Expr], bq: Sequence[Expr]) -> Expr:
    return expand(add(*bq) - add(*ap))


def _terminates(ap: Sequence[Expr]) -> bool:
    return any(a.is_integer is True and a.is_nonpositive is True for a in ap)


def _points(match: _Match, radius: int) -> list[_Point]:
    """The points of the theorem's family within ``radius`` shifts of its
    symbols, valid where the target is: finite values, no lower parameter
    a nonpositive integer, no upper one zero and, at 1, an excess at least
    the target's (or a terminating series); nearest first."""
    from sympy_extras.functions.elementary.complexes import re
    th = match.theorem
    p = len(th.ap)
    movable = [s for s in th.symbols if s not in th.fixed]
    target_excess = _excess(match.target[:p], match.target[p:])
    at_one = th.z0 == 1
    points: list[_Point] = []
    for shifts in product(range(-radius, radius + 1), repeat=len(movable)):
        rule = _rule(match.values)
        for s, shift in zip(movable, shifts):
            rule[s] = match.values[s] + shift
        slots = tuple(expand(_xreplace(slot, rule)) for slot in th.slots)
        distance = 0
        for x, y in zip(slots, match.target):
            k = _integer(x - y)
            if k is None:
                # (a shift of a symbol which moves a parameter by a fraction:
                # Gauss's second theorem with a + 1 has c + 1/2)
                distance = -1
                break
            distance += abs(k)
        if distance < 0:
            continue
        ap, bq = slots[:p], slots[p:]
        if any(b.is_integer is True and b.is_nonpositive is True for b in bq) or any(a == 0 for a in ap):
            continue
        if at_one and not _terminates(ap):
            gain = _integer(_excess(ap, bq) - target_excess)
            if gain is None:
                continue
            if gain < 0 and not (_excess(ap, bq).is_number and re(_excess(ap, bq)).is_positive is True):
                continue
        value = _xreplace(th.value, rule)
        if _is_infinite(value):
            continue
        points.append(_Point(slots, value, distance))
    points.sort(key=lambda pt: pt.distance)
    return points


def _companion(ap: Sequence[Expr], bq: Sequence[Expr], z: Symbol) -> ExprMatrix:
    """The matrix ``M`` of ``theta*B = M*B`` for ``B = (F, theta*F, ...)``
    and ``F = hyper(ap, bq, z)`` (the companion matrix of the
    hypergeometric equation, as :class:`~.hyperexpand.Formula` builds it)."""
    from sympy_extras.core.mul import mul
    from sympy_extras.polys.polytools import Poly
    x = Dummy('x')
    poly = Poly(x * mul(*[x + b - 1 for b in bq]) - z * mul(*[x + a for a in ap]), x)
    n = poly.degree() - 1
    m = ExprMatrix.eye(n).col_insert(0, ExprMatrix.zeros(n, 1))
    coeffs = poly.all_coeffs()
    last = list(reversed(coeffs[1:]))
    return m.row_insert(n, -ExprMatrix.from_rows([last]) / coeffs[0])


def _row(target: Sequence[Expr], origin: Sequence[Expr], p: int, z: Symbol, M: ExprMatrix) -> Optional[ExprMatrix]:
    """The row ``C`` of rational functions of ``z`` with ``F_target = C*B``,
    ``B`` the basis of the origin; ``None`` when the shift operators fail
    (a parameter which cancels)."""
    from .hyperexpand import HyperFunction, devise_plan, make_derivative_operator, make_simp
    r = M.rows
    start = ExprMatrix.from_rows([[ONE] + [ZERO] * (r - 1)])
    if tuple(target) == tuple(origin):
        return start
    try:
        ops = devise_plan(HyperFunction(target[:p], target[p:]), HyperFunction(origin[:p], origin[p:]), z)
        derivative = make_derivative_operator(M, z)
        simp = make_simp(z)
        row = start
        for op in reversed(ops):
            # (each step in lowest terms: the rows of hyperexpand's plans,
            # cancelled only inside the derivatives, grew to minutes)
            row = op.apply_matrix(row, derivative).applyfunc(simp)
        return row
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def _value_at(e: Expr, z: Symbol, z0: Expr) -> Optional[Expr]:
    """The value at ``z0`` of the rational function ``e`` of ``z`` in
    lowest terms; ``None`` at a pole."""
    from sympy_extras.polys.polytools import cancel
    numer, denom = cancel(e).as_numer_denom()
    d0 = expand(_xreplace(denom, {z: z0}))
    if d0 == 0 or _is_infinite(d0):
        return None
    return _xreplace(numer, {z: z0}) / d0


def _contiguous(match: _Match, radius: int = 2, tries: int = 12, reach: int = 6) -> Optional[Expr]:
    """The value of the target of ``match`` from ``r`` points of the
    theorem's lattice (module docstring)."""
    th = match.theorem
    p = len(th.ap)
    points = [pt for pt in _points(match, radius) if pt.distance <= reach]
    if not points:
        return None
    if points[0].distance == 0:
        return points[0].value
    z = Dummy('z')
    origin = points[0]
    M = _companion(origin.slots[:p], origin.slots[p:], z).applyfunc(_cancelled)
    r = M.rows
    target_row = _row(match.target, origin.slots, p, z, M)
    if target_row is None:
        return None
    rows: dict[int, Optional[ExprMatrix]] = {}

    def row_of(i: int) -> Optional[ExprMatrix]:
        if i not in rows:
            rows[i] = _row(points[i].slots, origin.slots, p, z, M)
        return rows[i]
    attempts = 0
    for others in combinations(range(1, min(len(points), 8)), r - 1):
        attempts += 1
        if attempts > tries:
            break
        chosen = [0] + list(others)
        matrix_rows: list[tuple[Expr, ...]] = []
        for i in chosen:
            ri = row_of(i)
            if ri is None:
                break
            matrix_rows.append(ri.row(0))
        if len(matrix_rows) != r:
            continue
        K = ExprMatrix.from_rows(matrix_rows)
        det = _cancelled(K.det())
        if det == 0:
            continue
        adj = K.adjugate()
        total: Expr = ZERO
        ok = True
        for j, i in enumerate(chosen):
            w = add(*[target_row[0, k] * adj[k, j] for k in range(r)]) / det
            w0 = _value_at(w, z, th.z0)
            if w0 is None:
                ok = False
                break
            total = total + w0 * points[i].value
        if ok and not _is_infinite(total):
            return total
    return None


def _cancelled(e: Expr) -> Expr:
    from sympy_extras.polys.polytools import cancel
    return cancel(e)


def _transforms(ap: Sequence[Expr], bq: Sequence[Expr], z0: Expr) -> list[tuple[Expr, tuple[Expr, ...], tuple[Expr, ...], Expr]]:
    """The function itself and, for ``2F1``, its forms by Euler's and
    Pfaff's transformations (DLMF 15.8.1): prefactor, parameters and
    argument."""
    out: list[tuple[Expr, tuple[Expr, ...], tuple[Expr, ...], Expr]] = [(ONE, tuple(ap), tuple(bq), z0)]
    if len(ap) == 2 and len(bq) == 1 and z0 != 1:
        a, b = ap
        c = bq[0]
        w = expand(z0 / (z0 - 1))
        out.append(((1 - z0)**(-a), (a, expand(c - b)), (c,), w))
        out.append(((1 - z0)**(-b), (expand(c - a), b), (c,), w))
        out.append(((1 - z0)**expand(c - a - b), (expand(c - a), expand(c - b)), (c,), z0))
    return out


def special_value(ap: Sequence[ExprLike], bq: Sequence[ExprLike], z: ExprLike, _depth: int = 0) -> Optional[Expr]:
    """The value of ``hyper(ap, bq, z)`` at a special argument ``z`` by a
    summation theorem or a contiguous version of one (module docstring);
    ``None`` when none applies.

    With symbolic parameters the closed form is the generic one; it may
    divide by a polynomial in the parameters (``2*a - 1`` and ``b - 1``
    below), and its zeros, where the generic form is undefined,
    are ``Piecewise`` cases with the value there (by this function again,
    or ``hyperexpand``, or the function itself). The poles of gamma functions are not cases:
    the closed form is undefined there (``nan``), as Gauss's theorem
    itself (``docs/conventions.md``).

    The theorems themselves are tried first; the contiguous versions,
    which need the rational functions of the shift operators, have a
    sixth of the time limit of the settings, and are not tried for a
    ``3F2`` with symbolic parameters (its rows over the field of the
    parameters take minutes). At ``z = 1`` a function with numerical
    parameters whose series diverges has no value (``None``).

    Parameters
    ==========

    ap, bq : the upper and lower parameters
    z : the argument, a number (``1``, ``-1``, ``1/2``, ...)

    Returns
    =======

    The closed form, the generic one for symbolic parameters, or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Rational, Symbol
    >>> from sympy_extras.simplify.hypersum import special_value
    >>> a, b = Symbol('a'), Symbol('b')
    >>> special_value([a, 1 - a], [Rational(3, 2)], Rational(1, 2))
    Piecewise((sqrt(2)*pi/4, Eq(a, 1/2)), ((sin(pi*a/2) - cos(pi*a/2))/(2*a - 1), True))
    >>> special_value([a, b], [2 + a - b], -1)
    Piecewise((a*lerchphi(exp_polar(I*pi), 1, a), Eq(b, 1)), (2**(a - 2*b)*(-gamma(a/2)*gamma(a/2 - b + 3/2) + gamma(a/2 + 1/2)*gamma(a/2 - b + 1))*gamma(a - b + 2)/(sqrt(pi)*(b - 1)*gamma(a)*gamma(a - 2*b + 2)), True))

    (Bailey's theorem, where ``gammasimp`` brings in ``2*a - 1``, and a
    contiguous version of Kummer's.)
    """
    from sympy_extras._timeout import attempt
    from sympy_extras.functions.elementary.complexes import re, unpolarify
    from sympy_extras.settings import settings
    aps = [expand(to_expr(a)) for a in ap]
    bqs = [expand(to_expr(b)) for b in bq]
    z0 = unpolarify(to_expr(z))
    if z0.free_symbols:
        return None
    p, q = len(aps), len(bqs)
    if not ((p == 2 and q == 1) or (p == q + 1 and z0 == 1 and p >= 3)):
        return None
    if z0 == 1 and not _terminates(aps):
        excess = _excess(aps, bqs)
        if excess.is_number and re(excess).is_positive is not True:
            return None
    symbolic = any(e.free_symbols for e in aps + bqs)
    if z0 == 1 and not symbolic:
        key = (tuple(sorted(aps, key=default_sort_key)), tuple(sorted(bqs, key=default_sort_key)))
        for upper, lower, constant in special_constants():
            if (upper, lower) == key:
                return constant
    candidates = [t for t in summation_theorems() if len(t.ap) == p and len(t.bq) == q]
    matches: list[tuple[Expr, _Match]] = []
    for prefactor, tap, tbq, w in _transforms(aps, bqs, z0):
        for theorem in candidates:
            if expand(theorem.z0 - w) != 0:
                continue
            for match in _matches(theorem, tap, tbq):
                if all(k == 0 for k in match.offsets):
                    value = _xreplace(theorem.value, _rule(match.values))
                    if not _is_infinite(value):
                        tidy = _tidy(prefactor * value)
                        return _with_cases(tidy, aps, bqs, z0, _depth) if symbolic else tidy
                matches.append((prefactor, match))
    if not matches or (symbolic and p >= 3):
        # (the rows of the shift operators of 3F2 over a field of symbolic
        # parameters took a minute each: only the theorems themselves)
        return None

    def contiguous() -> Optional[Expr]:
        for prefactor, match in matches:
            value = _contiguous(match, radius=1 if symbolic else 2, reach=3 if symbolic else 6)
            if value is not None:
                return _tidy(prefactor * value)
        return None
    budget = None if settings.timeout is None else settings.timeout / 6
    result = attempt(contiguous, budget, native=True)
    if result is None or not symbolic:
        return result
    return _with_cases(result, aps, bqs, z0, _depth)


def _with_cases(value: Expr, ap: Sequence[Expr], bq: Sequence[Expr], z0: Expr, depth: int) -> Optional[Expr]:
    """``value`` with ``Piecewise`` cases at the zeros of the polynomial
    factors of its denominator (``special_value``); ``None`` when a factor
    is not linear with a constant coefficient in one of its symbols."""
    from sympy_extras.core.mul import Mul
    from sympy_extras.core.power import Pow
    from sympy_extras.core.logic import Boolean
    from sympy_extras.core.relational import Eq
    from sympy_extras.functions.elementary.piecewise import Piecewise
    from sympy_extras.functions.special.hyper import hyper
    from sympy_extras.polys.polytools import Poly, factor_list
    _, denom = value.as_numer_denom()
    factors: list[Expr] = []
    for f in (denom.args if isinstance(denom, Mul) else (denom,)):
        base = f.base if isinstance(f, Pow) and isinstance(f.exp, Integer) else f
        if not base.free_symbols or not base.is_polynomial(*sorted(base.free_symbols, key=str)):
            continue
        for g, _ in factor_list(base)[1]:
            if g.free_symbols and g not in factors:
                factors.append(g)
    cases: list[tuple[Expr, Boolean]] = []
    for g in factors:
        solved: Optional[tuple[Symbol, Expr]] = None
        for symbol in sorted(g.free_symbols, key=str):
            assert isinstance(symbol, Symbol)
            poly = Poly(g, symbol)
            if poly.degree() == 1 and not poly.nth(1).free_symbols:
                solved = symbol, expand(-poly.nth(0) / poly.nth(1))
                break
        if solved is None:
            return None
        symbol, root = solved
        sub: Values = {symbol: root}
        sap = [expand(_xreplace(a, sub)) for a in ap]
        sbq = [expand(_xreplace(b, sub)) for b in bq]
        if any(b.is_integer is True and b.is_nonpositive is True for b in sbq):
            continue
        there = special_value(sap, sbq, z0, depth + 1) if depth < 2 else None
        if there is None:
            # (one symbol fewer: hyperexpand comes back here at most once
            # per symbol)
            from .hyperexpand import hyperexpand
            there = hyperexpand(hyper(sap, sbq, z0))
        cases.append((there, Eq(symbol, root)))
    if not cases:
        return value
    return Piecewise(*cases, (value, True))


def _tidy(e: Expr) -> Expr:
    from .gammasimp import gammasimp
    from .powsimp import powsimp
    try:
        r = gammasimp(e)
    except (ValueError, TypeError, ZeroDivisionError):
        return e
    return powsimp(r) if not _is_infinite(r) else e
