r"""Nonlinear recurrences: periodic, multiplicative, Riccati and conjugate maps.

The nonlinear methods of :func:`~sympy_extras.solvers.rsolve.rsolve`, which
:func:`rsolve_nonlinear` tries in this order after the linear one (a
recurrence is written with ``y(n + i)``, its least shift moved to ``y(n)``,
and it holds for every ``n >= 0``):

* :func:`rsolve_periodic`: an **autonomous** recurrence ``y(n + m) =
  F(y(n), ..., y(n + m - 1))``, ``F`` rational, whose map ``(y_0, ...,
  y_(m-1)) -> (y_1, ..., y_m)`` has a finite order ``p``: the iterates are
  computed on symbols until they come back to them, an identity of
  rational functions which proves that every solution has the period
  ``p``; the solution is a ``Piecewise`` in ``Mod(n, p)``. Möbius maps of
  finite order (``y(n + 1) = -1/(y(n) + 1)``, period 3; the order of a
  Möbius map with rational coefficients is 2, 3, 4 or 6), Lyness'
  recurrence ``y(n + 2) = (y(n + 1) + 1)/y(n)`` (period 5), Todd's
  ``y(n + 3) = (1 + y(n + 1) + y(n + 2))/y(n)`` (period 8) [5]_,
  ``y(n + 2) = y(n + 1)/y(n)`` (period 6). A periodic map is birational,
  so ``F`` must be of degree one in ``y(n)``; the search stops at the
  period ``_PERIOD_BOUND`` or when the degree of an iterate (in the
  unknowns and the parameters) passes ``_DEGREE_BOUND``. A Möbius map
  ``(a*y + b)/(c*y + d)`` is searched only when ``(a + d)**2/(a*d - b*c)``
  is a number (``2 + 2*cos(2*pi*j/p)`` for the order ``p``), up to the
  order 6 when it is rational, ``_MOBIUS_PERIOD_BOUND`` otherwise.
* :func:`rsolve_multiplicative`: ``y(n + m) = c(n)*y(n)**e_0*...*y(n + m -
  1)**e_(m-1)`` with rational exponents. The logarithms satisfy the linear
  recurrence ``w(n + m) = e_0*w(n) + ... + e_(m-1)*w(n + m - 1) + log
  c(n)``, solved without taking a logarithm: ``y(n) = y(0)**E_0(n)*...*y(m
  - 1)**E_(m-1)(n)*C(n)``, the exponents ``E_j`` solving the homogeneous
  recurrence from ``E_j(i) = [i = j]`` (by
  :func:`~sympy_extras.solvers.recurr.rsolve_linear`), and ``C(n)`` the
  solution from ``C(0) = ... = C(m - 1) = 1``: a factor ``b`` free of ``n``
  and a power ``b**g(n)`` of a base free of ``n`` give ``b**G(n)``, ``G``
  solving the recurrence with the right-hand side ``1`` or ``g(n)`` from
  zeros, and the other factors ``r(n)`` give ``Product(r(j)**h(n - 1 - j),
  (j, 0, n - 1))``, ``h = E_(m-1)`` the impulse response (with ``e_0 =
  -1``, ``m = 1``, ``y(n)*y(n + 1) = r(n)``, the products over the even and
  the odd ``j`` instead, closed by
  :func:`~sympy_extras.concrete.products.product`).
* :func:`rsolve_riccati`: ``y(n + 1) = (a*y(n) + b)/(c*y(n) + d)``, the
  coefficients functions of ``n``, ``c != 0``, ``a*d - b*c != 0`` [4]_.
  With a solution ``p`` free of ``n`` (a common root of ``c*p**2 + (d -
  a)*p - b`` for every ``n``; ``p = 0`` when ``b = 0``, the *Bernoulli*
  case ``y(n + 1) = a*y(n)/(c*y(n) + d)``) the substitution ``y = p +
  1/v`` gives the first order linear recurrence ``v(n + 1) = (c*p +
  d)**2/(a*d - b*c)*v(n) + c*(c*p + d)/(a*d - b*c)``; otherwise
  ``c(n)*y(n) + d(n) = u(n + 1)/u(n)`` gives the second order one ``u(n +
  2) - (d(n + 1) + a(n)*c(n + 1)/c(n))*u(n + 1) + c(n + 1)/c(n)*(a(n)*d(n)
  - b(n)*c(n))*u(n) = 0`` from ``u(0) = 1``, ``u(1) = c(0)*y(0) + d(0)``.
  Both are solved by :func:`~sympy_extras.solvers.recurr.rsolve_linear`.
  The substitutions fail at the nonnegative integer zeros of ``a*d - b*c``
  (and of ``c`` for the second): the first values up to the last of them
  are computed by the recurrence, and the solution starts after it, the
  first values cases ``Eq(n, k)``. When ``a*d - b*c`` vanishes identically
  every step after the first gives ``a/c``.
* :func:`rsolve_map`: an autonomous first order ``y(n + 1) = f(y(n))``, ``f``
  a rational function of degree ``k >= 2`` with an *exceptional point* (a
  point whose preimage is itself, or a cycle of two such points) [1]_
  [2]_: the critical points of multiplicity ``k - 1`` (the multiple roots
  of ``P'*Q - P*Q'`` for ``f = P/Q``, and infinity) are the candidates.
  Two of them fixed: the Möbius map ``M`` sending them to ``0`` and
  infinity conjugates ``f`` to ``c*z**k``; swapped: to ``c*z**(-k)``; one
  fixed: ``M`` sending it to infinity conjugates ``f`` to a polynomial,
  which is solved when it is affinely conjugate to a monomial or to a
  Chebyshev polynomial up to sign, ``A*g(x) + B = s*D_k(A*x + B)``, ``s =
  +-1``, ``D_k(t + 1/t) = t**k + t**(-k)`` the Dickson polynomial
  (``D_k(2*x) = 2*T_k(x)``) [3]_. Then with ``w(0) = t + 1/t``, ``w(n) =
  s**n*(t**(k**n) + t**(-k**n))``. Examples: ``y(n + 1) = y(n)**2 - 2``,
  ``2*y(n)**2 - 1``, the Chebyshev polynomials, the logistic map ``r*y*(1 -
  y)`` at ``r = 4`` (Schröder's ``sin(2**n*t)**2`` [6]_) and ``r = 2``,
  Newton's iteration ``(y**2 + a)/(2*y)`` for a square root. The maps
  without an exceptional point (Lattès maps, ``y**2 + c`` for ``c != 0,
  -2``) are not solved.

Behaviour decisions (also in ``docs/conventions.md``):

* without initial values the free values are the constants ``C0, C1,
  ...`` (``y(0), ..., y(m - 1)``); ``init`` gives values for some of them;
  a value at an index ``>= m`` gives ``None``;
* no logarithm is taken: with integer exponents a multiplicative
  recurrence is solved for every value, negative and complex ones
  included. With other rational exponents the powers are the principal
  ones: the solution is returned when it is right for every value (first
  order, exponent ``|e| < 1``, the factors of ``c(n)`` positive: the
  argument of ``y(n)`` stays in ``(-pi, pi]``), or when the initial values
  given are positive numbers and the factors of ``c(n)`` are positive
  (every value is then positive); otherwise ``None``;
* the iterates of a map conjugate to a Chebyshev polynomial are written
  with ``2*cos(k**n*acos(w(0)/2))`` when ``w(0)`` is a real number in
  ``[-2, 2]``, with ``t**(k**n) + t**(-k**n)``, ``t = (w(0) + sqrt(w(0)**2
  - 4))/2``, otherwise (both are right for every complex value);
* an initial value at which the closed form is undefined though the
  sequence is (the point a conjugacy sends to infinity, which is fixed or
  in a 2-cycle) gets its own case ``Eq(C0, value)``;
* a periodic solution is ``Piecewise((y(0), Eq(Mod(n, p), 0)), ..., (y(p -
  1), True))``, also for a multiplicative or a Riccati recurrence which is
  periodic (``y(n + 1) = 1/y(n)``);
* the cases of the isolated values of the parameters (a Riccati recurrence
  or a map) have the time of
  :func:`~sympy_extras._special_values.with_special_values`; when it runs
  out before they are all found and decided the answer is ``None``, as for
  :func:`~sympy_extras.solvers.recurr.rsolve_linear`, not the general
  formula, which may be undefined at a value not reached.

The module is written on the core and does not import SymPy.

References
==========

.. [1] A. F. Beardon, *Iteration of Rational Functions*, Graduate Texts in
   Mathematics 132, Springer, 1991, §4.1 (exceptional points: a rational
   map with one is conjugate to a polynomial, with two to ``z**(+-k)``).
.. [2] J. F. Ritt, Periodic functions with a multiplication theorem, Trans.
   Amer. Math. Soc. 23 (1922) 16–25 (the rational maps with closed form
   iterates: powers, Chebyshev polynomials and Lattès maps).
.. [3] R. Lidl, G. L. Mullen, G. Turnwald, *Dickson Polynomials*, Longman,
   1993, ch. 2.
.. [4] S. Elaydi, *An Introduction to Difference Equations*, 3rd ed.,
   Springer, 2005, ch. 2 (Riccati equations reduced to linear ones).
.. [5] E. A. Grove, G. Ladas, *Periodicities in Nonlinear Difference
   Equations*, Chapman & Hall/CRC, 2005 (Lyness' and Todd's recurrences).
.. [6] E. Schröder, Ueber iterirte Functionen, Math. Ann. 3 (1870)
   296–322.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Sequence, Union

from sympy_extras._numeric import proved_zero
from sympy_extras.concrete.expr_with_limits import Product, Sum
from sympy_extras.concrete.products import product
from sympy_extras.concrete.summations import summation
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, to_expr
from sympy_extras.core.function import AppliedUndef, Function, expand, expand_power_base
from sympy_extras.core.intfunc import integer_nthroot
from sympy_extras.core.logic import And, true
from sympy_extras.core.mod import mod
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity, Rational
from sympy_extras.core.power import Pow, pow as power, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.piecewise import PairLike, Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.elementary.trigonometric import acos, cos
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polyroots import roots
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.simplify.powsimp import powsimp
from sympy_extras.simplify.radsimp import denom, numer, radsimp
from sympy_extras.solvers.recurr import rsolve_linear

__all__ = ['iterate_map', 'rsolve_map', 'rsolve_multiplicative', 'rsolve_nonlinear', 'rsolve_periodic',
           'rsolve_riccati']

ZERO = Integer(0)
ONE = Integer(1)
TWO = Integer(2)
MINUS_ONE = Integer(-1)

#: the longest period looked for (``_MOBIUS_PERIOD_BOUND`` for the first order)
_PERIOD_BOUND = 12
_MOBIUS_PERIOD_BOUND = 30
#: the largest total degree of an iterate in the search for a period
_DEGREE_BOUND = 12

#: the initial values as given: ``{y(0): ...}``, ``{0: ...}`` or a list
InitLike = Union[Mapping[AppliedUndef, Union[Expr, int]], Mapping[int, Union[Expr, int]], Sequence[Union[Expr, int]]]
Equation = Union[Expr, Eq]


# --- the equation ----------------------------------------------------------------------------------------------

def _difference(equation: Equation) -> Expr:
    return add(equation.lhs, mul(MINUS_ONE, equation.rhs)) if isinstance(equation, Eq) else equation


def _index(y: AppliedUndef) -> Symbol:
    argument = y.args[0] if len(y.args) == 1 else None
    if not isinstance(argument, Symbol):
        raise ValueError("%s is not a function of one symbol" % (y,))
    return argument


def _shifts(expr: Expr, y: AppliedUndef, n: Symbol) -> list[int]:
    """The shifts ``i`` of the applications ``y(n + i)`` in ``expr``."""
    shifts: list[int] = []
    for t in expr.atoms(AppliedUndef):
        if isinstance(t, AppliedUndef) and t.func == y.func:
            point = t.args[0] if len(t.args) == 1 else None
            offset = expand(point - n) if isinstance(point, Expr) else None
            if not isinstance(offset, Integer):
                raise ValueError("%s is not a shift of %s by an integer" % (t, y))
            shifts.append(offset.p)
    if not shifts:
        raise ValueError("no %s in the equation" % (y,))
    return sorted(set(shifts))


def _init_values(init: Optional[InitLike], y: AppliedUndef) -> dict[int, Expr]:
    """The initial values by index."""
    values: dict[int, Expr] = {}
    if init is None:
        return values
    if isinstance(init, Mapping):
        for key, value in init.items():
            if isinstance(key, int):
                values[key] = to_expr(value)
                continue
            point = key.args[0] if isinstance(key, AppliedUndef) and len(key.args) == 1 else None
            if not isinstance(key, AppliedUndef) or key.func != y.func or not isinstance(point, Integer):
                raise ValueError("%s is not a value of %s at an integer" % (key, y))
            values[point.p] = to_expr(value)
        return values
    for i, value in enumerate(init):
        values[i] = to_expr(value)
    return values


def _at(y: AppliedUndef, point: Expr) -> AppliedUndef:
    """The application of the function of ``y`` at ``point``."""
    value = y.func(point)
    if not isinstance(value, AppliedUndef):
        raise TypeError('%s is not an undefined function' % (y.func,))
    return value


def _applied(name: str, n: Symbol) -> AppliedUndef:
    """``name(n)`` for a new undefined function."""
    value = Function(name)(n)
    if not isinstance(value, AppliedUndef):
        raise TypeError(name)
    return value


def _constant(i: int) -> Symbol:
    return Symbol('C%d' % i)


def _shifted(e: Expr, n: Symbol, k: Union[int, Expr]) -> Expr:
    """``e`` with ``n`` replaced by ``n + k``."""
    return to_expr(e.subs(n, add(n, Integer(k) if isinstance(k, int) else k)))


def _undefined(e: Expr) -> bool:
    return any(isinstance(a, (ComplexInfinity, NaN, Infinity, NegativeInfinity)) for a in e.atoms())


@dataclass(frozen=True)
class _Explicit:
    """``y(n + m) = value``, the shift ``y(n + i)`` written as ``unknowns[i]``."""
    value: Expr
    unknowns: tuple[Dummy, ...]
    n: Symbol
    values: Mapping[int, Expr]

    @property
    def order(self) -> int:
        return len(self.unknowns)

    def start(self) -> list[Expr]:
        """The first values: given, or the constants ``C0, C1, ...``."""
        return [self.values.get(i, _constant(i)) for i in range(self.order)]


def _explicit(equation: Equation, y: AppliedUndef, init: Optional[InitLike]) -> Optional[_Explicit]:
    """The recurrence solved for its highest shift, the least moved to
    ``y(n)``; ``None`` when it is not of degree one in the highest shift,
    when its least shift is above ``y(n)`` (``y(0)`` free in another
    sense) or when ``init`` gives a value beyond the first ``m``."""
    values = _init_values(init, y)
    n = _index(y)
    expr = _difference(equation)
    shifts = _shifts(expr, y, n)
    least = shifts[0]
    if least > 0:
        return None
    if least:
        expr = _shifted(expr, n, -least)
    m = shifts[-1] - least
    if m < 1 or any(k < 0 or k >= m for k in values):
        return None
    unknowns = [Dummy('u%d' % i) for i in range(m + 1)]
    replaced = to_expr(expr.subs({y.func(add(n, Integer(s))): u for s, u in enumerate(unknowns)}))
    top = unknowns[m]
    fraction = together(replaced)
    if denom(fraction).has(top):
        return None
    try:
        poly = Poly(numer(fraction), top)
    except BasePolynomialError:
        return None
    if poly.degree() != 1:
        return None
    a, b = poly.all_coeffs()
    if a.has(top) or b.has(top):
        return None
    return _Explicit(together(mul(MINUS_ONE, b, power(a, -1))), tuple(unknowns[:m]), n, values)


def _rational(e: Expr, gens: Sequence[Expr]) -> Optional[tuple[Poly, Poly]]:
    """The numerator and the denominator of ``e`` as polynomials in ``gens``
    whose coefficients are free of them; ``None`` when ``e`` is no rational
    function of them."""
    e = cancel(e)
    try:
        P, Q = Poly(numer(e), *gens), Poly(denom(e), *gens)
    except BasePolynomialError:
        return None
    if any(c.has(*gens) for p in (P, Q) for c in p.coeffs()):
        return None
    return P, Q


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is proved zero (by cancellation, or as a number)."""
    reduced = cancel(expand(e))
    if reduced == ZERO:
        return True
    if not reduced.is_number:
        reduced = cancel(radsimp(reduced))
        return reduced == ZERO
    return proved_zero(reduced)


def _cyclic(terms: Sequence[Expr], n: Symbol) -> Expr:
    """The sequence of period ``len(terms)`` repeating ``terms``."""
    p = len(terms)
    if p == 1:
        return terms[0]
    pairs: list[PairLike] = [(terms[i], Eq(mod(n, Integer(p)), Integer(i))) for i in range(p - 1)]
    pairs.append((terms[p - 1], true))
    return Piecewise(*pairs)


def _with_first_values(firsts: Sequence[Expr], general: Expr, n: Symbol) -> Expr:
    """``Piecewise((firsts[0], Eq(n, 0)), ..., (general, True))``, without
    the first values which ``general`` gives."""
    pairs: list[PairLike] = []
    for i, v in enumerate(firsts):
        at = to_expr(general.subs(n, Integer(i)))
        if not _undefined(at) and not at.has(Product) and _is_zero(add(at, mul(MINUS_ONE, v))):
            continue
        pairs.append((v, Eq(n, Integer(i))))
    if not pairs:
        return general
    pairs.append((general, true))
    return piecewise(*pairs)


# --- periodic recurrences --------------------------------------------------------------------------------------

def _period(F: Expr, unknowns: Sequence[Dummy]) -> Optional[list[Expr]]:
    """The iterates ``Y_0, ..., Y_(p-1)`` (in the unknowns) of a map of
    finite order ``p``; ``None`` when none is found within the bounds."""
    m = len(unknowns)
    rational = _rational(F, unknowns)
    if rational is None:
        return None
    P, Q = rational
    if max(P.degree(unknowns[0]), Q.degree(unknowns[0])) != 1:
        return None
    bound = _PERIOD_BOUND
    if m == 1:
        # a Moebius map has the finite order p > 1 only if trace**2/det is
        # 2 + 2*cos(2*pi*j/p), j prime to p: a number, and 0, 1, 2, 3 (p =
        # 2, 3, 4, 6) when it is rational (the iteration below proves it)
        a, b, c, d = P.nth(1), P.nth(0), Q.nth(1), Q.nth(0)
        det = cancel(add(mul(a, d), mul(MINUS_ONE, b, c)))
        if det == ZERO:
            return None
        ratio = cancel(mul(power(add(a, d), 2), power(det, -1)))
        if ratio.free_symbols:
            return None
        if isinstance(ratio, Rational):
            if ratio not in (ZERO, ONE, TWO, Integer(3)):
                return None
            bound = 6
        else:
            bound = _MOBIUS_PERIOD_BOUND
    # the degrees in the parameters too: they grow when the map is not periodic
    gens = list(unknowns) + sorted(F.free_symbols - set(unknowns), key=default_sort_key)
    target: list[Expr] = list(unknowns)
    terms: list[Expr] = list(unknowns)
    while len(terms) < bound + m:
        rule: dict[Basic, Basic] = dict(zip(unknowns, terms[-m:]))
        following = cancel(to_expr(F.xreplace(rule)))
        degrees = _rational(following, gens)
        if degrees is None or max(degrees[0].total_degree(), degrees[1].total_degree()) > _DEGREE_BOUND:
            return None
        terms.append(following)
        p = len(terms) - m
        if terms[p:] == target:
            return terms[:p]
    return None


def rsolve_periodic(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of an autonomous recurrence ``y(n + m) = F(y(n), ...,
    y(n + m - 1))``, ``F`` rational, all of whose solutions are periodic, as
    a ``Piecewise`` in ``Mod(n, p)``; ``None`` when no period is found (see
    the module docstring), or when a value of the sequence from ``init``
    is undefined.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.nonlinear_recurrences import rsolve_periodic
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_periodic(Eq(y(n + 1), -1/(y(n) + 1)), y(n))
    Piecewise((C0, Eq(Mod(n, 3), 0)), (-1/(C0 + 1), Eq(Mod(n, 3), 1)), ((-C0 - 1)/C0, True))
    >>> rsolve_periodic(Eq(y(n + 2), (y(n + 1) + 1)/y(n)), y(n), [1, 2])
    Piecewise((1, Eq(Mod(n, 5), 0)), (2, Eq(Mod(n, 5), 1)), (3, Eq(Mod(n, 5), 2)), (2, Eq(Mod(n, 5), 3)), (1, True))
    """
    explicit = _explicit(equation, y, init)
    if explicit is None or explicit.value.has(explicit.n):
        return None
    period = _period(explicit.value, explicit.unknowns)
    if period is None:
        return None
    m, p = explicit.order, len(period)
    start = explicit.start()
    values = list(start)
    # the values by the recurrence, up to the return to the initial ones
    while len(values) < p + m:
        rule: dict[Basic, Basic] = dict(zip(explicit.unknowns, values[-m:]))
        following = cancel(to_expr(explicit.value.xreplace(rule)))
        if _undefined(following):
            return None
        values.append(following)
    if not all(_is_zero(add(values[p + i], mul(MINUS_ONE, start[i]))) for i in range(m)):
        return None
    return _cyclic(values[:p], explicit.n)


# --- multiplicative recurrences --------------------------------------------------------------------------------

def _monomial(value: Expr, unknowns: Sequence[Dummy]) -> Optional[tuple[Expr, list[Rational]]]:
    """``(c, [e_0, ...])`` with ``value = c*unknowns[0]**e_0*...``, the
    exponents rational numbers and ``c`` free of the unknowns."""
    exponents: list[Rational] = [ZERO for _ in unknowns]
    coefficient: list[Expr] = []
    for factor in Mul.make_args(expand_power_base(value)):
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE)
        if isinstance(base, Dummy) and base in unknowns:
            if not isinstance(exponent, Rational):
                return None
            i = unknowns.index(base)
            sum_ = add(exponents[i], exponent)
            if not isinstance(sum_, Rational):
                return None
            exponents[i] = sum_
        elif factor.has(*unknowns):
            return None
        else:
            coefficient.append(factor)
    return mul(*coefficient), exponents


@dataclass(frozen=True)
class _Coefficient:
    """``c(n) = constant*base_0**exponent_0(n)*...*rest(n)``."""
    constant: Expr
    powers: tuple[tuple[Expr, Expr], ...]
    rest: Expr


def _split_coefficient(c: Expr, n: Symbol) -> _Coefficient:
    constant: list[Expr] = []
    powers: list[tuple[Expr, Expr]] = []
    rest: list[Expr] = []
    for factor in Mul.make_args(c):
        if not factor.has(n):
            constant.append(factor)
        elif isinstance(factor, Pow) and not factor.base.has(n):
            powers.append((factor.base, factor.exp))
        else:
            rest.append(factor)
    return _Coefficient(mul(*constant), tuple(powers), mul(*rest))


def _positive(e: Expr) -> bool:
    return e.is_positive is True


def _real_polynomial(g: Expr, n: Symbol) -> bool:
    try:
        poly = Poly(g, n)
    except BasePolynomialError:
        return False
    return all(c.is_real is True for c in poly.coeffs())


def _positive_for_nonnegative(e: Expr, n: Symbol) -> bool:
    """Whether ``e`` is proved positive at every integer ``n >= 0``: a
    product of positive constants and of rational functions of ``n``
    whose coefficients are nonnegative numbers, the constant terms
    positive (or of positive powers of them)."""
    for factor in Mul.make_args(e):
        if not factor.has(n):
            if not _positive(factor):
                return False
            continue
        base, exponent = (factor.base, factor.exp) if isinstance(factor, Pow) else (factor, ONE)
        if not base.has(n):
            if not (_positive(base) and _real_polynomial(exponent, n)):
                return False
            continue
        if exponent.has(n) or exponent.is_real is not True:
            return False
        try:
            poly = Poly(base, n)
        except BasePolynomialError:
            return False
        coefficients = poly.all_coeffs()
        if not all(c.is_number and c.is_nonnegative is True for c in coefficients) or not _positive(coefficients[-1]):
            return False
    return True


def _principal_powers_hold(coefficient: _Coefficient, exponents: Sequence[Rational], start: Sequence[Expr],
                           given: bool, n: Symbol) -> bool:
    """Whether the closed form with principal powers is right for
    non-integer exponents (see the module docstring)."""
    if not _positive(coefficient.constant) and coefficient.constant != ONE:
        return False
    if not all(_positive(b) and _real_polynomial(g, n) for b, g in coefficient.powers):
        return False
    if coefficient.rest != ONE and not _positive_for_nonnegative(coefficient.rest, n):
        return False
    if len(exponents) == 1 and -1 < exponents[0] < 1:
        return True
    return given and all(v.is_number and _positive(v) for v in start)


def _alternating_product(r: Expr, n: Symbol) -> Expr:
    """``prod_(j < n) r(j)**((-1)**(n - 1 - j))`` by the parity of ``n``,
    the products over the even and the odd ``j`` closed by ``product``."""
    i = _index_symbol(r)
    N = Dummy('N')

    def at(shift: int) -> Expr:
        return _shifted_to(r, n, add(mul(TWO, i), Integer(shift)))

    even = product(mul(at(1), power(at(0), -1)), (i, ZERO, add(N, MINUS_ONE)))
    odd = mul(_shifted_to(r, n, ZERO), product(mul(at(2), power(at(1), -1)), (i, ZERO, add(N, MINUS_ONE))))
    pairs: list[PairLike] = [(to_expr(even.subs(N, mul(n, Rational(1, 2)))), Eq(mod(n, TWO), ZERO)),
                             (to_expr(odd.subs(N, mul(add(n, MINUS_ONE), Rational(1, 2)))), true)]
    return piecewise(*pairs)


def _shifted_to(e: Expr, n: Symbol, point: Expr) -> Expr:
    return to_expr(e.subs(n, point))


def _index_symbol(avoid: Expr) -> Symbol:
    for name in ('j', 'k', 'i', 'l'):
        candidate = Symbol(name)
        if candidate not in avoid.free_symbols:
            return candidate
    return Dummy('j')


def _linear_operator(exponents: Sequence[Rational], z: AppliedUndef, n: Symbol) -> Expr:
    """``z(n + m) - e_0*z(n) - ... - e_(m-1)*z(n + m - 1)``."""
    m = len(exponents)
    return add(_at(z, add(n, Integer(m))), *[mul(-e, _at(z, add(n, Integer(i)))) for i, e in enumerate(exponents)])


def rsolve_multiplicative(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of ``y(n + m) = c(n)*y(n)**e_0*...*y(n + m - 1)**e_(m-1)``
    with rational exponents: ``y(0)**E_0(n)*...*C(n)`` (see the module
    docstring); ``None`` for another equation, for a linear one (left to
    :func:`~sympy_extras.solvers.recurr.rsolve_linear`), when the linear
    recurrence of the exponents is not solved, or when the principal
    powers of non-integer exponents are not proved right.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol, sqrt
    >>> from sympy_extras.solvers.nonlinear_recurrences import rsolve_multiplicative
    >>> n, c = Symbol('n'), Symbol('c')
    >>> y = Function('y')
    >>> rsolve_multiplicative(Eq(y(n + 1), c*y(n)**3), y(n))
    C0**(3**n)*c**(3**n/2 - 1/2)
    >>> rsolve_multiplicative(Eq(y(n + 1), y(n)**2), y(n), {y(0): -1})
    (-1)**(2**n)
    >>> rsolve_multiplicative(Eq(y(n + 1), 2**n*y(n)**2), y(n), [1])
    2**(2**n - n - 1)
    >>> rsolve_multiplicative(Eq(y(n + 1), (n + 1)*y(n)**2), y(n), [1])
    Product((j + 1)**(2**(-j + n - 1)), (j, 0, n - 1))
    >>> rsolve_multiplicative(Eq(y(n + 1), sqrt(y(n))), y(n))
    C0**(2**(-n))
    """
    explicit = _explicit(equation, y, init)
    if explicit is None:
        return None
    m, n = explicit.order, explicit.n
    monomial = _monomial(explicit.value, explicit.unknowns)
    if monomial is None:
        return None
    c, exponents = monomial
    if c == ZERO or all(e == ZERO for e in exponents):
        return None
    if sum(1 for e in exponents if e == ONE) == 1 and sum(1 for e in exponents if e != ZERO) == 1:
        # y(n + m) = c(n)*y(n + i): linear
        return None
    coefficient = _split_coefficient(c, n)
    start = explicit.start()
    if not all(isinstance(e, Integer) for e in exponents) and not _principal_powers_hold(
            coefficient, exponents, start, len(explicit.values) == m, n):
        return None
    z = _applied('_e', n)
    operator = _linear_operator(exponents, z, n)
    factors: list[Expr] = []
    impulse: Expr = ZERO
    for which in range(m):
        unit: dict[AppliedUndef, Union[Expr, int]] = {_at(z, Integer(i)): Integer(int(i == which)) for i in range(m)}
        exponent = rsolve_linear(operator, z, unit)
        if exponent is None:
            return None
        factors.append(power(start[which], exponent))
        impulse = exponent
    zeros: dict[AppliedUndef, Union[Expr, int]] = {_at(z, Integer(i)): ZERO for i in range(m)}
    rest = coefficient.rest
    if coefficient.constant != ONE:
        exponent = rsolve_linear(add(operator, MINUS_ONE), z, zeros)
        if exponent is None:
            return None
        factors.append(power(coefficient.constant, exponent))
    for base, g in coefficient.powers:
        exponent = rsolve_linear(add(operator, mul(MINUS_ONE, g)), z, zeros)
        if exponent is None:
            rest = mul(rest, power(base, g))
        else:
            factors.append(power(base, exponent))
    if rest != ONE:
        if m == 1 and exponents[0] == MINUS_ONE:
            factors.append(_alternating_product(rest, n))
        else:
            index = _index_symbol(add(rest, impulse))
            term = power(_shifted_to(rest, n, index),
                         _shifted_to(impulse, n, add(n, MINUS_ONE, mul(MINUS_ONE, index))))
            factors.append(Product(term, (index, ZERO, add(n, MINUS_ONE))))
    return mul(*factors)


# --- the cases of the parameters ------------------------------------------------------------------------------

def _parameters(expr: Expr, values: Mapping[int, Expr], n: Symbol) -> list[Symbol]:
    return sorted({s for e in [expr, *values.values()] for s in e.free_symbols
                   if isinstance(s, Symbol) and not isinstance(s, Dummy) and s != n}, key=default_sort_key)


def _free_of_n_factors(e: Expr, n: Symbol) -> list[Expr]:
    """The factors of the numerator of ``e`` free of ``n``: their zeros in
    the parameters make ``e`` vanish for every ``n``."""
    num = numer(together(e))
    symbols = sorted(num.free_symbols, key=default_sort_key)
    if not symbols:
        return []
    try:
        factors = Poly(num, *symbols).factor_list()[1]
    except BasePolynomialError:
        return []
    return [f.as_expr() for f, _ in factors if not f.as_expr().has(n) and f.as_expr().free_symbols]


def _with_parameter_cases(value: Expr, equation: Equation, y: AppliedUndef, values: Mapping[int, Expr],
                          degenerate_parts: Sequence[Expr]) -> Optional[Expr]:
    """``value`` with a case for each isolated value of the parameters of
    the equation at which it is undefined, or at which the recurrence
    degenerates (``degenerate_parts`` vanish there: a lower degree, a map
    which is constant), solved again there by
    :func:`~sympy_extras.solvers.rsolve.rsolve`
    (:func:`~sympy_extras._special_values.with_special_values`). The
    cases of the first values and of the initial values come after them.
    ``None`` when the time of the cases runs out before they are all found
    and decided, as for
    :func:`~sympy_extras.solvers.recurr.rsolve_linear` (known bugs, batch
    31): ``value`` may be undefined at a value not reached (Newton's map
    ``(y**2 + a)/(2*y)`` is ``0/0`` at ``a = 0``)."""
    from sympy_extras._special_values import CasesIncomplete, Point, undefined_at, with_special_values
    from sympy_extras.assumptions.ask import Assumptions
    from sympy_extras.solvers.rsolve import rsolve
    n = _index(y)
    expr = _difference(equation)
    parameters = _parameters(expr, values, n)
    if not parameters:
        return value
    heads: list[PairLike] = []
    tail = value
    if isinstance(value, Piecewise) and value.args[-1].cond == true and all(
            not (set(parameters) & pair.cond.free_symbols) for pair in value.args[:-1]):
        heads = [(pair.expr, pair.cond) for pair in value.args[:-1]]
        tail = value.args[-1].expr

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        rule: dict[Basic, Basic] = {k: v for k, v in point.items()}
        start = {k: to_expr(v.xreplace(rule)) for k, v in values.items()}
        return rsolve(to_expr(expr.xreplace(rule)), y, start or None)

    def defined(point: Point) -> bool:
        return not undefined_at(expr, point) and not any(undefined_at(v, point) for v in values.values())

    def degenerate(branch: Expr) -> list[Expr]:
        return list(degenerate_parts)

    marker = Dummy('generic')
    marked = add(tail, marker)
    try:
        found = with_special_values(marked, parameters, None, compute, defined, degenerate=degenerate, complete=True)
    except CasesIncomplete:
        return None
    if found == marked or not (isinstance(found, Piecewise) and found.args[-1].cond == true
                               and found.args[-1].expr == marked
                               and not any(pair.has(marker) for pair in found.args[:-1])):
        return value
    pairs: list[PairLike] = [(pair.expr, pair.cond) for pair in found.args[:-1]] + heads
    if isinstance(tail, Piecewise):
        pairs.extend((pair.expr, pair.cond) for pair in tail.args)
    else:
        pairs.append((tail, true))
    return Piecewise(*pairs)


# --- Riccati recurrences ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Moebius:
    """``y(n + 1) = (a*y(n) + b)/(c*y(n) + d)``."""
    a: Expr
    b: Expr
    c: Expr
    d: Expr

    def at(self, n: Symbol, k: Union[int, Expr]) -> _Moebius:
        return _Moebius(_shifted(self.a, n, k), _shifted(self.b, n, k), _shifted(self.c, n, k), _shifted(self.d, n, k))

    def step(self, n: Symbol, k: int, v: Expr) -> Expr:
        """The value after ``v`` at the index ``k``."""
        point = Integer(k)
        a, b, c, d = (to_expr(e.subs(n, point)) for e in (self.a, self.b, self.c, self.d))
        den = cancel(add(mul(c, v), d))
        if den == ZERO:
            return ComplexInfinity()
        return cancel(mul(add(mul(a, v), b), power(den, -1)))

    def determinant(self) -> Expr:
        return cancel(add(mul(self.a, self.d), mul(MINUS_ONE, self.b, self.c)))


def _moebius_form(explicit: _Explicit) -> Optional[_Moebius]:
    if explicit.order != 1:
        return None
    u = explicit.unknowns[0]
    rational = _rational(explicit.value, [u])
    if rational is None:
        return None
    P, Q = rational
    if P.degree() > 1 or Q.degree() > 1:
        return None
    return _Moebius(P.nth(1), P.nth(0), Q.nth(1), Q.nth(0))


def _nonnegative_integer_zeros(e: Expr, n: Symbol) -> list[int]:
    """The nonnegative integer zeros in ``n`` of the numerator of ``e``
    which its linear factors give."""
    num = numer(together(e))
    if not num.has(n):
        return []
    try:
        poly = Poly(num, n)
    except BasePolynomialError:
        return []
    if any(c.has(n) for c in poly.coeffs()):
        return []
    zeros: list[int] = []
    for factor, _ in poly.factor_list()[1]:
        if factor.degree() == 1:
            root = cancel(mul(MINUS_ONE, factor.nth(0), power(factor.nth(1), -1)))
            if isinstance(root, Integer) and root.p >= 0:
                zeros.append(root.p)
    return zeros


def _constant_solutions(form: _Moebius, n: Symbol) -> list[Expr]:
    """The solutions free of ``n`` (and of the unknown) which the linear
    factors of ``c*p**2 + (d - a)*p - b``, common to every ``n``, give."""
    p = Dummy('p')
    num = numer(together(add(mul(form.c, power(p, 2)), mul(add(form.d, mul(MINUS_ONE, form.a)), p),
                             mul(MINUS_ONE, form.b))))
    # the powers c**g(n) are independent of n for this purpose
    kernels = sorted({e for e in num.atoms(Pow) if isinstance(e, Pow) and e.exp.has(n) and not e.base.has(n)},
                     key=default_sort_key)
    try:
        by_n = Poly(num, n, *kernels)
    except BasePolynomialError:
        return [ZERO] if form.b == ZERO else []
    common: Optional[Poly] = None
    for coefficient in by_n.coeffs():
        if coefficient.has(n):
            return []
        try:
            part = Poly(coefficient, p)
        except BasePolynomialError:
            return []
        common = part if common is None else common.gcd(part)
    if common is None or common.degree() < 1:
        return []
    found: list[Expr] = []
    for factor, _ in common.factor_list()[1]:
        if factor.degree() == 1:
            found.append(cancel(mul(MINUS_ONE, factor.nth(0), power(factor.nth(1), -1))))
    return sorted(found, key=lambda v: (v != ZERO, default_sort_key(v)))


def _power_kernels(e: Basic, n: Symbol, found: dict[Basic, Basic]) -> None:
    """The powers ``b**g(n)`` of ``e`` outside its sums and products, each
    mapped to a dummy for ``b**h(n)`` or to its reciprocal, ``h`` the
    exponent with no minus sign to extract and ``1/b`` written ``b``
    (``(1/a)**n`` is ``1/a**n``: ``n`` is an integer)."""
    if isinstance(e, (Sum, Product)):
        return
    if isinstance(e, Pow) and e.exp.has(n) and not e.base.has(n) and e not in found:
        base, exponent = e.base, e.exp
        if isinstance(base, Pow) and base.exp == MINUS_ONE:
            base, exponent = base.base, mul(MINUS_ONE, exponent)
        sign = exponent.could_extract_minus_sign()
        positive = power(base, mul(MINUS_ONE, exponent) if sign else exponent)
        dummy = next((d for d, k in found.items() if k == positive and isinstance(d, Dummy)), None)
        if dummy is None:
            dummy = Dummy('k')
            found[dummy] = positive
        found[e] = power(dummy, -1) if sign else dummy
        return
    for argument in e.args:
        _power_kernels(argument, n, found)


def _tidy_branch(e: Expr, n: Symbol) -> Expr:
    """A quotient of exponential sums brought to one fraction (the powers
    ``b**n`` kept whole: their bases are not expanded)."""
    found: dict[Basic, Basic] = {}
    _power_kernels(e, n, found)
    masks: dict[Basic, Basic] = {k: v for k, v in found.items() if not isinstance(k, Dummy)}
    unmasks: dict[Basic, Basic] = {k: v for k, v in found.items() if isinstance(k, Dummy)}
    masked = to_expr(e.xreplace(masks)) if masks else e
    combined = powsimp(expand(together(masked)))
    constants = any(s.name.startswith('C') and s.name[1:].isdigit() for s in combined.free_symbols
                    if isinstance(s, Symbol))
    tidy = together(combined) if constants else cancel(together(combined))
    # (subs rather than xreplace: the terms are sorted again)
    return to_expr(tidy.subs(unmasks)) if unmasks else tidy


def _tidy(e: Expr, n: Symbol) -> Expr:
    """``e`` with its ``Piecewise`` parts folded, the cases ``Eq(n, k)``
    with ``k < 0`` dropped and the others evaluated at their point."""
    folded = piecewise_fold(e)
    if not isinstance(folded, Piecewise):
        return _tidy_branch(folded, n)
    pairs: list[PairLike] = []
    for pair in folded.args:
        value, condition = pair.expr, pair.cond
        if isinstance(condition, Eq) and condition.lhs == n and isinstance(condition.rhs, Integer):
            if condition.rhs.p < 0:
                continue
            value = to_expr(value.subs(n, condition.rhs))
        pairs.append((_tidy_branch(value, n), condition))
    return piecewise(*pairs)


def _first_values(form: _Moebius, n: Symbol, y0: Expr, count: int) -> Optional[list[Expr]]:
    values = [y0]
    for k in range(count):
        following = form.step(n, k, values[-1])
        if _undefined(following):
            return None
        values.append(following)
    return values


def _riccati_by_solution(form: _Moebius, p: Expr, n: Symbol, y0: Expr) -> Optional[Expr]:
    """``y = p + 1/v``, ``v`` the solution of a first order linear
    recurrence (``p`` a solution free of ``n``)."""
    det = form.determinant()
    e = cancel(add(mul(form.c, p), form.d))
    bad = _nonnegative_integer_zeros(det, n)
    start = max(bad) + 1 if bad else 0
    firsts = _first_values(form, n, y0, start)
    if firsts is None:
        return None
    yN = firsts[start]
    if _is_zero(add(yN, mul(MINUS_ONE, p))):
        return _with_first_values(firsts[:start], p, n)
    A = _shifted(cancel(mul(power(e, 2), power(det, -1))), n, start)
    B = _shifted(cancel(mul(form.c, e, power(det, -1))), n, start)
    T = Dummy('T')
    solution = _first_order_linear(A, B, n, T)
    if solution is None:
        return None
    general = to_expr(add(p, power(solution, -1)).subs(T, power(add(yN, mul(MINUS_ONE, p)), -1)))
    general = _tidy(general, n)
    return _with_first_values(firsts[:start], _shifted(general, n, -start), n)


def _first_order_linear(A: Expr, B: Expr, n: Symbol, v0: Expr) -> Optional[Expr]:
    """The solution of ``v(n + 1) = A(n)*v(n) + B(n)``, ``v(0) = v0``, by
    :func:`~sympy_extras.solvers.recurr.rsolve_linear`, or else as
    ``P(n)*(v0 + Sum(B(i)/P(i + 1), (i, 0, n - 1)))`` with ``P(n) =
    Product(A(j), (j, 0, n - 1))``, closed by ``product`` and ``summation``
    where they can (``A`` must not vanish at an integer ``n >= 0``)."""
    v = _applied('_v', n)
    solution = rsolve_linear(add(_at(v, add(n, ONE)), mul(MINUS_ONE, A, v), mul(MINUS_ONE, B)), v, {_at(v, ZERO): v0})
    if solution is not None:
        return solution
    if A.has(v) or B.has(v):
        return None
    i = _index_symbol(add(A, B, v0))
    j = Dummy('j')
    P = product(_shifted_to(A, n, j), (j, ZERO, add(n, MINUS_ONE)))
    if _undefined(P) or P == ZERO:
        return None
    term = mul(_shifted_to(B, n, i), power(_shifted_to(P, n, add(i, ONE)), -1))
    total = summation(term, (i, ZERO, add(n, MINUS_ONE))) if B != ZERO else ZERO
    return mul(P, add(v0, total))


def _riccati_by_linearisation(form: _Moebius, n: Symbol, y0: Expr) -> Optional[Expr]:
    """``c(n)*y(n) + d(n) = u(n + 1)/u(n)``, ``u`` the solution of a second
    order linear recurrence."""
    det = form.determinant()
    bad = _nonnegative_integer_zeros(det, n) + _nonnegative_integer_zeros(form.c, n)
    start = max(bad) + 1 if bad else 0
    firsts = _first_values(form, n, y0, start)
    if firsts is None:
        return None
    shifted = form.at(n, start)
    a, b, c, d = shifted.a, shifted.b, shifted.c, shifted.d
    ratio = cancel(mul(_shifted(c, n, 1), power(c, -1)))
    u = _applied('_u', n)
    linear = add(_at(u, add(n, TWO)),
                 mul(MINUS_ONE, add(_shifted(d, n, 1), mul(a, ratio)), _at(u, add(n, ONE))),
                 mul(ratio, add(mul(a, d), mul(MINUS_ONE, b, c)), u))
    first = expand(add(mul(to_expr(c.subs(n, ZERO)), firsts[start]), to_expr(d.subs(n, ZERO))))
    init: dict[AppliedUndef, Union[Expr, int]] = {_at(u, ZERO): ONE, _at(u, ONE): first}
    solution = rsolve_linear(cancel(linear), u, init)
    if solution is None:
        return None
    following = _shifted(solution, n, 1)
    general = _tidy(mul(add(mul(following, power(solution, -1)), mul(MINUS_ONE, d)), power(c, -1)), n)
    return _with_first_values(firsts[:start], _shifted(general, n, -start), n)


def rsolve_riccati(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of ``y(n + 1) = (a*y(n) + b)/(c*y(n) + d)``, ``c != 0``,
    the coefficients functions of ``n``, through a solution free of ``n``
    and a first order linear recurrence, or the second order linear
    recurrence of ``u`` with ``c(n)*y(n) + d(n) = u(n + 1)/u(n)`` (see the
    module docstring); ``None`` for another equation, when the linear
    recurrence is not solved, or when the time of the cases of the
    parameters runs out.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.nonlinear_recurrences import rsolve_riccati
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_riccati(Eq(y(n + 1), (2*y(n) + 1)/(y(n) + 2)), y(n), {y(0): 0})
    (3**n - 1)/(3**n + 1)

    The Bernoulli case ``b = 0``, with a coefficient vanishing at ``n = 0``:

    >>> rsolve_riccati(Eq(y(n + 1), y(n)/(n*y(n) + 1)), y(n))
    2*C0/(C0*n**2 - C0*n + 2)
    """
    explicit = _explicit(equation, y, init)
    if explicit is None:
        return None
    form = _moebius_form(explicit)
    if form is None or form.c == ZERO:
        return None
    n = explicit.n
    y0 = explicit.start()[0]
    det = form.determinant()
    if det == ZERO:
        return None
    solution: Optional[Expr] = None
    for p in _constant_solutions(form, n):
        solution = _riccati_by_solution(form, p, n, y0)
        if solution is not None:
            break
    if solution is None:
        solution = _riccati_by_linearisation(form, n, y0)
    if solution is None:
        return None
    return _with_parameter_cases(solution, equation, y, explicit.values,
                                 _free_of_n_factors(det, n) + _free_of_n_factors(form.c, n))


# --- autonomous maps conjugate to powers and Chebyshev polynomials ---------------------------------------------

def _dickson(k: int, x: Expr) -> Expr:
    """``D_k(x)``, with ``D_k(t + 1/t) = t**k + t**(-k)``."""
    previous: Expr = TWO
    current = x
    for _ in range(k - 1):
        previous, current = current, expand(add(mul(x, current), mul(MINUS_ONE, previous)))
    return current


def _square_root(e: Expr) -> Expr:
    """A square root of the rational function ``e``, free of radicals
    when it is a square."""
    e = cancel(e)
    num, den = numer(e), denom(e)
    parts: list[Expr] = []
    for part in (num, den):
        try:
            content, factors = Poly(part, *sorted(part.free_symbols, key=default_sort_key)).sqf_list() \
                if part.free_symbols else (part, [])
        except BasePolynomialError:
            return sqrt(e)
        if any(k % 2 for _, k in factors):
            return sqrt(e)
        parts.append(mul(sqrt(content), *[power(f.as_expr(), k // 2) for f, k in factors]))
    return cancel(mul(parts[0], power(parts[1], -1)))


def _chebyshev_conjugacy(g: Poly, x: Symbol) -> Optional[tuple[Expr, Expr, int]]:
    """``(A, B, s)`` with ``A*g(x) + B = s*D_k(A*x + B)``, ``s = +-1``."""
    k = g.degree()
    lc, sub = g.nth(k), g.nth(k - 1)
    sign = 1
    if k == 2:
        if cancel(add(mul(lc, g.nth(0)), mul(sub, Rational(1, 2)), mul(Rational(-1, 4), power(sub, 2)), TWO)) != ZERO:
            return None
        A, B = lc, mul(sub, Rational(1, 2))
    else:
        delta = cancel(add(mul(Integer(k - 1), power(sub, 2)), mul(Integer(-2*k), lc, g.nth(k - 2))))
        if delta == ZERO:
            return None
        A = _square_root(mul(Integer(2*k*k), power(lc, 2), power(delta, -1)))
        s = cancel(mul(power(A, k - 1), power(lc, -1)))
        if s == MINUS_ONE:
            sign = -1
        elif s != ONE:
            return None
        B = cancel(mul(A, sub, power(mul(Integer(k), lc), -1)))
        if sign == -1 and k % 2 == 0:
            A, B, sign = mul(MINUS_ONE, A), mul(MINUS_ONE, B), 1
    identity = add(mul(A, g.as_expr()), B, mul(Integer(-sign), _dickson(k, add(mul(A, x), B))))
    if not _is_zero(identity):
        return None
    return A, B, sign


def _dickson_power(w0: Expr, K: Expr) -> Expr:
    """``t**K + t**(-K)`` for ``t + 1/t = w0``."""
    if w0.is_number and w0.is_real is True and (w0 - 2).is_nonpositive is True and (w0 + 2).is_nonnegative is True:
        return mul(TWO, cos(mul(K, acos(mul(w0, Rational(1, 2))))))
    # any square root will do: the two values of t are swapped
    square = together(add(power(w0, 2), Integer(-4)))
    root = mul(_radical(expand(numer(square))), power(_square_root(denom(square)), -1))
    halves = (expand(mul(add(w0, root), Rational(1, 2))), expand(mul(add(w0, mul(MINUS_ONE, root)), Rational(1, 2))))
    return add(power(halves[0], K), power(halves[1], K))


def _radical(e: Expr) -> Expr:
    """``sqrt(e)`` with the content of the polynomial ``e`` taken out of the
    root (``sqrt(16*x**2 - 16)`` is ``4*sqrt(x**2 - 1)``)."""
    if e.is_number or not e.free_symbols:
        return sqrt(e)
    try:
        content, primitive = Poly(e, *sorted(e.free_symbols, key=default_sort_key)).primitive()
    except BasePolynomialError:
        return sqrt(e)
    rest = primitive.as_expr()
    if not (content.is_number and content.is_real is True):
        return sqrt(e)
    if content.is_negative is True:
        content, rest = mul(MINUS_ONE, content), mul(MINUS_ONE, rest)
    return mul(sqrt(content), sqrt(rest))


def _exact_root(c: Expr, k: int) -> Optional[Expr]:
    """A rational ``a`` with ``a**k = c``, for a rational ``c`` (``c`` itself
    for ``k = 1``); ``None`` when there is none or ``c`` is no number."""
    if k == 1:
        return c
    if not isinstance(c, Rational) or c == ZERO:
        return None
    sign = -1 if c.p < 0 else 1
    if sign < 0 and k % 2 == 0:
        return None
    p, exact_p = integer_nthroot(abs(c.p), k)
    q, exact_q = integer_nthroot(c.q, k)
    if not (exact_p and exact_q):
        return None
    return Rational(sign*p, q)


def _polynomial_iterate(g: Poly, x: Symbol, start: Expr, n: Symbol) -> Optional[Expr]:
    """``g^n(start)`` for a polynomial affinely conjugate to a monomial or
    to a Chebyshev polynomial up to sign."""
    k = g.degree()
    if k < 2:
        return None
    lc, sub = g.nth(k), g.nth(k - 1)
    K = power(Integer(k), n)
    E = mul(add(K, MINUS_ONE), Rational(1, k - 1))
    p = cancel(mul(MINUS_ONE, sub, power(mul(Integer(k), lc), -1)))
    if _is_zero(add(g.as_expr(), mul(MINUS_ONE, lc, power(add(x, mul(MINUS_ONE, p)), k)), mul(MINUS_ONE, p))):
        # g(x) - p = lc*(x - p)**k; with a**(k - 1) = lc, a*(g(x) - p) = (a*(x - p))**k
        a = _exact_root(lc, k - 1)
        if a is None:
            return add(p, mul(power(lc, E), power(add(start, mul(MINUS_ONE, p)), K)))
        return add(p, mul(power(expand(mul(a, add(start, mul(MINUS_ONE, p)))), K), power(a, -1)))
    conjugacy = _chebyshev_conjugacy(g, x)
    if conjugacy is None:
        return None
    A, B, sign = conjugacy
    w0 = expand(add(mul(A, start), B))
    w = _dickson_power(w0, K)
    if sign == -1:
        w = mul(power(MINUS_ONE, n), w)
    return mul(add(w, mul(MINUS_ONE, B)), power(A, -1))


#: a point of the Riemann sphere: ``None`` is infinity
Point = Optional[Expr]


def _image(P: Poly, Q: Poly, x: Symbol, q: Point) -> Point:
    """``f(q)`` for ``f = P/Q``."""
    if q is None:
        if P.degree() > Q.degree():
            return None
        if P.degree() < Q.degree():
            return ZERO
        return cancel(mul(P.LC(), power(Q.LC(), -1)))
    den = to_expr(Q.as_expr().subs(x, q))
    if _is_zero(den):
        return None
    return cancel(radsimp(expand(mul(to_expr(P.as_expr().subs(x, q)), power(den, -1)))))


def _same(p: Point, q: Point) -> bool:
    if p is None or q is None:
        return p is None and q is None
    return _is_zero(add(p, mul(MINUS_ONE, q)))


def _moebius_value(q1: Expr, q2: Point, v: Point) -> Expr:
    """``M(v)`` for ``M(y) = (y - q1)/(y - q2)`` (``y - q1`` when ``q2`` is
    infinity)."""
    if v is None:
        return ONE if q2 is not None else ComplexInfinity()
    if q2 is None:
        return add(v, mul(MINUS_ONE, q1))
    return cancel(radsimp(mul(add(v, mul(MINUS_ONE, q1)), power(add(v, mul(MINUS_ONE, q2)), -1))))


def _power_conjugate(q1: Expr, q2: Point, c: Expr, k: int, start: Expr, n: Symbol, swap: bool) -> Expr:
    """``M^-1(c**E*M(start)**K)``, the iterate of ``c*z**k`` (``c*z**(-k)``
    with ``swap``), written over one denominator."""
    K = power(Integer(-k if swap else k), n)
    E = mul(add(ONE, mul(MINUS_ONE, K)), Rational(1, k + 1)) if swap else mul(add(K, MINUS_ONE), Rational(1, k - 1))
    if q2 is None:
        return add(q1, mul(power(c, E), power(add(start, mul(MINUS_ONE, q1)), K)))
    first = power(add(start, mul(MINUS_ONE, q2)), K)
    second = mul(power(c, E), power(add(start, mul(MINUS_ONE, q1)), K))
    return mul(add(mul(q1, first), mul(MINUS_ONE, q2, second)), power(add(first, mul(MINUS_ONE, second)), -1))


def _candidates(P: Poly, Q: Poly, x: Symbol, k: int) -> Optional[tuple[list[Point], Optional[Poly]]]:
    """The points of local degree ``k`` (critical of multiplicity ``k - 1``):
    the finite ones of a split factor and infinity in the list, an
    irreducible quadratic factor separately."""
    W = Poly(expand(add(mul(P.diff(x).as_expr(), Q.as_expr()), mul(MINUS_ONE, P.as_expr(), Q.diff(x).as_expr()))), x)
    if W.is_zero:
        return None
    points: list[Point] = []
    if 2*k - 2 - W.degree() == k - 1:
        points.append(None)
    quadratic: Optional[Poly] = None
    for part, multiplicity in W.sqf_list()[1]:
        if multiplicity != k - 1:
            continue
        for factor, _ in part.factor_list()[1]:
            if factor.degree() == 1:
                points.append(cancel(mul(MINUS_ONE, factor.nth(0), power(factor.nth(1), -1))))
            elif factor.degree() == 2 and quadratic is None:
                quadratic = factor
            else:
                return None
    return points, quadratic


def _sorted_roots(S: Poly) -> list[Expr]:
    found = roots(S, multiple=True)
    return sorted(found, key=default_sort_key, reverse=True) if isinstance(found, list) else []


@dataclass(frozen=True)
class _Iterate:
    """The closed form of the iterates, and the initial values at which it
    is undefined though the sequence is, with the cycle of the sequence
    there (a point the conjugacy sends to infinity, fixed or in a
    2-cycle)."""
    formula: Expr
    special: tuple[tuple[Expr, tuple[Expr, ...]], ...] = ()


def _rational_iterate(P: Poly, Q: Poly, x: Symbol, start: Expr, n: Symbol) -> Optional[_Iterate]:
    """``f^n(start)`` for ``f = P/Q`` with an exceptional point."""
    if Q.degree() == 0:
        g = Poly(cancel(mul(P.as_expr(), power(Q.as_expr(), -1))), x)
        formula = _polynomial_iterate(g, x, start, n)
        return None if formula is None else _Iterate(formula)
    k = max(P.degree(), Q.degree())
    found = _candidates(P, Q, x, k)
    if found is None:
        return None
    points, quadratic = found
    f_infinity = _image(P, Q, x, None)
    if quadratic is not None:
        # conjugate roots: both fixed, swapped, or not exceptional
        S = quadratic
        pair = _sorted_roots(S)
        if len(pair) != 2 or points:
            return None
        q1, q2 = pair
        fixed = Poly(add(P.as_expr(), mul(MINUS_ONE, x, Q.as_expr())), x).rem(S).is_zero
        total = cancel(mul(MINUS_ONE, S.nth(1), power(S.nth(2), -1)))
        swapped = Poly(add(P.as_expr(), mul(MINUS_ONE, add(total, mul(MINUS_ONE, x)), Q.as_expr())), x).rem(S).is_zero
        if fixed:
            return _Iterate(_power_conjugate(q1, q2, _moebius_value(q1, q2, f_infinity), k, start, n, False))
        if swapped:
            return _Iterate(_power_conjugate(q1, q2, _moebius_value(q1, q2, f_infinity), k, start, n, True),
                            ((q1, (q1, q2)), (q2, (q2, q1))))
        return None
    images = [_image(P, Q, x, q) for q in points]
    fixed_points = [q for q, image in zip(points, images) if q is not None and _same(q, image)]
    if len(fixed_points) == 2:
        # two totally invariant points (infinity is not one: f is no polynomial)
        q1, q2 = fixed_points
        return _Iterate(_power_conjugate(q1, q2, _moebius_value(q1, q2, f_infinity), k, start, n, False))
    if len(points) == 2 and _same(images[0], points[1]) and _same(images[1], points[0]):
        # a 2-cycle of totally ramified points
        finite = [q for q in points if q is not None]
        q1 = finite[0]
        if len(finite) == 2:
            q2 = finite[1]
            c = _moebius_value(q1, q2, f_infinity)
            return _Iterate(_power_conjugate(q1, q2, c, k, start, n, True), ((q1, (q1, q2)), (q2, (q2, q1))))
        # q1 <-> infinity: f(q1 + z) - q1 = c/z**k
        image = _image(P, Q, x, add(q1, ONE))
        if image is None:
            return None
        return _Iterate(_power_conjugate(q1, None, cancel(add(image, mul(MINUS_ONE, q1))), k, start, n, True))
    if len(fixed_points) == 1:
        # one totally invariant point q: 1/(y - q) conjugates f to a polynomial
        q = fixed_points[0]
        zed = Dummy('z')
        moved = to_expr(mul(P.as_expr(), power(Q.as_expr(), -1)).subs(x, add(q, power(zed, -1))))
        conjugate = cancel(power(add(moved, mul(MINUS_ONE, q)), -1))
        if denom(conjugate).has(zed):
            return None
        try:
            G = Poly(conjugate, zed)
        except BasePolynomialError:
            return None
        w = _polynomial_iterate(G, zed, power(add(start, mul(MINUS_ONE, q)), -1), n)
        if w is None:
            return None
        return _Iterate(add(q, power(w, -1)), ((q, (q,)),))
    return None


def _sample_check(formula: Expr, f: Expr, x: Symbol, T: Symbol, n: Symbol) -> bool:
    """Whether ``formula`` (in the initial value ``T``) gives the iterates of
    ``f`` at ``n = 0, 1, 2``, exactly, at a few rational initial values and
    values of the parameters; at least one sample must be defined."""
    parameters = sorted((f.free_symbols | formula.free_symbols) - {x, T, n}, key=default_sort_key)
    checked = False
    for attempt in range(3):
        rule: dict[Basic, Basic] = {s: Rational(7 + 4*attempt + 3*i, 11 + 2*i + attempt)
                                    for i, s in enumerate(parameters)}
        g = to_expr(f.xreplace(rule))
        value: Expr = Rational(13 + 5*attempt, 5 + 2*attempt)
        rule[T] = value
        here = to_expr(formula.xreplace(rule))
        defined = True
        for k in range(3):
            computed = to_expr(here.subs(n, Integer(k)))
            if _undefined(value) or _undefined(computed):
                defined = False
                break
            if not _is_zero(add(computed, mul(MINUS_ONE, value))):
                return False
            value = cancel(to_expr(g.subs(x, value)))
        checked = checked or defined
    return checked


def iterate_map(f: Expr, x: Symbol, start: Expr, n: Symbol) -> Optional[Expr]:
    """The ``n``-th iterate ``f(f(...f(start)))`` of a rational function
    ``f`` of ``x`` of degree two or more, free of ``n``, in closed form when
    ``f`` has an exceptional point (see the module docstring); ``None``
    otherwise. The initial values at which the closed form is undefined
    though the sequence is get cases of their own. The closed form is
    checked exactly at ``n = 0, 1, 2`` on a few samples before it is
    returned.

    Examples
    ========

    >>> from sympy_extras.core import Integer, Rational, Symbol
    >>> from sympy_extras.solvers.nonlinear_recurrences import iterate_map
    >>> x, n = Symbol('x'), Symbol('n')
    >>> iterate_map(x**2 - 2, x, Integer(3), n)
    (3/2 - sqrt(5)/2)**(2**n) + (sqrt(5)/2 + 3/2)**(2**n)
    >>> iterate_map(4*x*(1 - x), x, Rational(1, 4), n)
    1/2 - cos(2**n*pi/3)/2
    >>> iterate_map(2*x*(1 - x), x, Symbol('a'), n)
    1/2 - (1 - 2*a)**(2**n)/2
    """
    f = cancel(f)
    rational = _rational(f, [x])
    if rational is None or f.has(n):
        return None
    P, Q = rational
    if max(P.degree(), Q.degree()) < 2:
        return None
    T = Dummy('T')
    generic = _rational_iterate(P, Q, x, T, n)
    if generic is None or not _sample_check(generic.formula, f, x, T, n):
        return None
    iterate = _rational_iterate(P, Q, x, start, n)
    if iterate is None:
        return None
    pairs: list[PairLike] = []
    for value, cycle in iterate.special:
        difference = cancel(add(start, mul(MINUS_ONE, value)))
        if _is_zero(difference):
            return _cyclic(cycle, n)
        if difference.is_number:
            continue
        at = Eq(start, value)
        if len(cycle) == 1:
            pairs.append((cycle[0], at))
        else:
            pairs.extend([(cycle[0], And(at, Eq(mod(n, TWO), ZERO))), (cycle[1], at)])
    if not pairs:
        return iterate.formula
    pairs.append((iterate.formula, true))
    return Piecewise(*pairs)


def rsolve_map(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of ``y(n + 1) = f(y(n))``, ``f`` rational of degree two
    or more and free of ``n``, by :func:`iterate_map`, with cases for the
    isolated values of the parameters at which it fails or the map
    degenerates; ``None`` when it does not apply, or when the time of those
    cases runs out.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Rational, Symbol
    >>> from sympy_extras.solvers.nonlinear_recurrences import rsolve_map
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_map(Eq(y(n + 1), 2*y(n)**2 - 1), y(n), {y(0): Rational(1, 2)})
    cos(2**n*pi/3)
    """
    explicit = _explicit(equation, y, init)
    if explicit is None or explicit.order != 1 or explicit.value.has(explicit.n):
        return None
    x = Dummy('x')
    rule: dict[Basic, Basic] = {explicit.unknowns[0]: x}
    f = to_expr(explicit.value.xreplace(rule))
    solution = iterate_map(f, x, explicit.start()[0], explicit.n)
    if solution is None:
        return None
    rational = _rational(f, [x])
    if rational is None:
        return solution
    P, Q = rational
    # where the degree drops: a common root, a vanishing leading coefficient
    resultant = P.resultant(Q)
    parts = [P.LC(), Q.LC()] + ([resultant.as_expr()] if isinstance(resultant, Poly) else [resultant])
    return _with_parameter_cases(solution, equation, y, explicit.values,
                                 [e for e in parts if e.free_symbols - {explicit.n}])


def rsolve_nonlinear(equation: Equation, y: AppliedUndef, init: Optional[InitLike] = None) -> Optional[Expr]:
    """The solution of a nonlinear recurrence by the first of
    :func:`rsolve_periodic`, :func:`rsolve_multiplicative`,
    :func:`rsolve_riccati` and :func:`rsolve_map` which solves it; ``None``
    when none does.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.nonlinear_recurrences import rsolve_nonlinear
    >>> n = Symbol('n')
    >>> y = Function('y')
    >>> rsolve_nonlinear(Eq(y(n + 1), 1/y(n)), y(n))
    Piecewise((C0, Eq(Mod(n, 2), 0)), (1/C0, True))
    >>> rsolve_nonlinear(Eq(y(n + 1), y(n)**2 - 2), y(n), [3])
    (3/2 - sqrt(5)/2)**(2**n) + (sqrt(5)/2 + 3/2)**(2**n)
    """
    explicit = _explicit(equation, y, init)
    if explicit is None:
        return None
    linear = _linear_after_cancellation(explicit, y)
    if linear is not None:
        return linear
    for method in (rsolve_periodic, rsolve_multiplicative, rsolve_riccati, rsolve_map):
        solution = method(equation, y, init)
        if solution is not None:
            return solution
    return None


def _linear_after_cancellation(explicit: _Explicit, y: AppliedUndef) -> Optional[Expr]:
    """The solution of a recurrence which is linear once ``y(n + m)`` is
    written as one cancelled fraction (``y(n + 1) = (1 - y(n))/(y(n) -
    1)``, ``-1`` wherever it is defined), by ``rsolve_linear``."""
    rational = _rational(explicit.value, explicit.unknowns)
    if rational is None:
        return None
    P, Q = rational
    if Q.total_degree() > 0 or P.total_degree() > 1:
        return None
    n, m = explicit.n, explicit.order
    rule: dict[Basic, Basic] = {u: _at(y, add(n, Integer(i))) for i, u in enumerate(explicit.unknowns)}
    value = to_expr(cancel(explicit.value).xreplace(rule))
    start: dict[AppliedUndef, Union[Expr, int]] = {_at(y, Integer(k)): v for k, v in explicit.values.items()}
    return rsolve_linear(add(_at(y, add(n, Integer(m))), mul(MINUS_ONE, value)), y, start or None)
