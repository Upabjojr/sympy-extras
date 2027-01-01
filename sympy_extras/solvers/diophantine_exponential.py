r"""Exponential Diophantine equations: the integer solutions of equations in
which unknowns are exponents of integer (or rational) bases, alone or with
polynomial terms in other unknowns.

:func:`diophantine` sends here every equation with an unknown in an
exponent (:func:`has_exponential`); :func:`diop_exponential` writes it as a
sum of terms ``c * y**d * b**(a*n + e)`` and solves these shapes:

* **sums of powers** (no polynomial term): ``2**x + 3**y = 5**z``,
  ``3**x - 2**y = 1``, ``2**x + 2**y = 2**z``. The S-unit equation is
  solved by :func:`~sympy_extras.solvers.exponential_diophantine.power_sum_solutions`:
  families along the directions in which every term scales alike, Pillai's
  equation by Baker's method (:func:`~sympy_extras.solvers.exponential_diophantine.pillai`),
  equal valuations at the primes shared by every term, two cancelling
  pairs (``2**x + 3**y = 2**z + 3**w``: the family ``x = z``, ``y = w``
  and the points which valuations and Baker's method bound,
  :func:`~sympy_extras.solvers.exponential_diophantine.cancelling_pair_solutions`),
  and otherwise congruences which bound one exponent (Bertók and Hajdu);
* **one unknown** in exponents and polynomials: ``2**n = n**2``, by the
  dominance of the largest base
  (:func:`~sympy_extras.solvers.exponential_diophantine.exponential_polynomial_roots`);
* **a polynomial equal to a power**, ``P(y) = r*b**x``:

  - ``P`` of degree 1: the ``x`` in residue classes (``r*b**x`` modulo the
    leading coefficient is eventually periodic), families in a
    nonnegative parameter;
  - a ``p``-adic obstruction (``P`` has no root in ``Z_p`` for a prime
    ``p`` of ``b``): ``v_p(P(y))`` is bounded, hence ``x`` (``2**x + 3 =
    y**2``: ``y**2 = 3`` has no 2-adic root);
  - ``P`` of degree 2: ``X**2 + D = K*b**x`` after completing the square,
    the Ramanujan–Nagell equation (``x**2 + 7 = 2**n``), by Pell equations
    and Baker's method
    (:func:`~sympy_extras.solvers.exponential_diophantine.ramanujan_nagell`);
    ``D = 0`` gives families;
  - ``P = a*(u*y + v)**k + g`` with ``k >= 3``: ``x = k*q + j`` turns it
    into the Thue equations ``a*Y**k - r*u**k*b**j*W**k = -g*u**k`` with
    ``W = b**q`` (:func:`~sympy_extras.solvers.diophantine.diophantine`,
    :func:`~sympy_extras.solvers.thue_equation.thue`);

* **a polynomial in one unknown equal to a sum of powers** in other
  unknowns, ``P(y) = sum_i r_i prod_k b_ik**n_k`` (``2**x + 3**y = z**2``,
  ``2**x*3**y + 1 = z**2``, ``y = 2**x + 3**z``):

  - the negative exponents are bounded by valuations: the sum is an
    integer, so a term whose valuation at a prime is negative and below
    those of all the others cannot occur; a bound found for one exponent
    serves for the next (``10**x + 5**z``), and where two valuations can
    tie (``3**x + 3**z``) the tie ``x = z`` is solved apart, with one
    unknown less; each exponent below 0 is fixed in turn;
  - ``P`` linear: the powers modulo the leading coefficient are
    eventually periodic, families in residue classes of the exponents;
  - ``P`` quadratic: ``Y**2 = sum`` after completing the square. A sieve
    by congruences modulo prime powers (the method of Bertók and Hajdu
    [1]_ with the values of ``P`` in place of zero) shows that the
    exponents above a threshold lie in parity classes in which one of two
    terms is a square ``V**2`` (or, at a prime, in which the valuation of
    the sum is odd wherever one term has the least valuation: then only
    the ties of two valuations are left, solved apart); then ``(Y - V)(Y +
    V) = W``, each factor
    a signed divisor of the coefficient times powers of the primes of
    ``W``, and their difference ``2 V`` is a three-term S-unit equation
    (:func:`~sympy_extras.solvers.exponential_diophantine.power_sum_solutions`),
    in which a prime which divides no base of ``V`` divides one of the
    factors only (``2**x*3**y*5**z + 1 = w**2``: sixteen equations in
    three unknowns rather than one in six);
    the exponents below the threshold are fixed one at a time;
  - higher degrees: the sieve must exclude every class of large
    exponents;

* **a definite binary quadratic form equal to a power**, ``Q(x, z) =
  r*b**y`` (``x**2 + z**2 = 2**y``): when ``p**2 | Q`` forces ``p | x, z``
  at every prime ``p`` of ``b``, the solutions are ``b**t`` times those of
  the two least exponents (families); when ``b`` has one prime ``p``
  which splits, to the first power, and ``Q`` is the norm form of a ring
  of integers with unique factorisation (``x**2 + z**2 = 5**y``:
  ``x + z*I = unit*(1 + 2*I)**t_0*(1 - 2*I)**t_1``), the families of
  the factorisations of ``x + z*omega``, written with powers of complex
  quadratic integers whose values are integers;
* **a quadratic form which splits into two linear factors equal to a
  power** of a prime power ``b``, ``L1(x, z)*L2(x, z) = r*b**y`` (``z**2 -
  x**2 = 2**y``): each factor is a signed divisor of ``r`` times a power
  of the prime, and the integrality conditions are periodic in the two
  exponents: families in two nonnegative parameters.

Every finite answer is complete (the methods prove it), every family gives
solutions only, and the families and the points together give every
solution. Other shapes raise ``NotImplementedError``.

Behaviour decisions (also in ``docs/conventions.md``):

* the unknowns range over all the integers unless their assumptions say
  otherwise (``nonnegative``, ``positive``, ``negative``, ``nonpositive``
  bound them; the parity and the other assumptions filter): ``2**x`` at
  ``x < 0`` is a fraction, and solutions with negative exponents count
  (``3**x + 6**y = 2**z`` has ``(-1, -1, -1)``: ``1/3 + 1/6 = 1/2``);
* every solution is returned, with or without ``permute``;
* the parameters of the families are ``t`` (``t_0, t_1, ...`` for several),
  declared ``nonnegative`` when they range over the nonnegative integers
  only; a family over all the integers has a parameter without sign; an
  unknown which the equation leaves free (``x`` even in ``(-1)**x + y**2
  = 5``) has a parameter ``n1, n2, ...``, as in ``diophantine``;
* ``NotImplementedError`` for the equations of other shapes and when the
  congruences do not bound the exponents, never an incomplete answer;
* the families of a norm form at a split prime are written with powers of
  the quadratic integers, ``((1 - 2*I)**t_0*(1 + 2*I)**t_1 + (1 -
  2*I)**t_1*(1 + 2*I)**t_0)/2`` for ``x**2 + y**2 = 5**n``, integers for
  every value of the parameters (as the families of a Pell equation are
  written with ``sqrt(2)``);
* a point which one of the families contains is not listed (every
  solution in one member of the answer where possible).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine import diophantine
>>> x, y, z, n = symbols('x y z n', integer=True)
>>> sorted(diophantine(2**x + 3**y - 5**z))
[(1, 1, 1), (2, 0, 1), (4, 2, 2)]
>>> sorted(diophantine(x**2 + 7 - 2**y))     # Ramanujan-Nagell
[(-181, 15), (-11, 7), (-5, 5), (-3, 4), (-1, 3), (1, 3), (3, 4), (5, 5), (11, 7), (181, 15)]
>>> sorted(diophantine(2**x + 3 - y**2))
[(0, -2), (0, 2)]
>>> sorted(diophantine(2**x + 2**y - 2**z), key=str)
[(t, t, t + 1)]
>>> sorted(diophantine(2**x*3**y + 1 - z**2))           # Stormer: z**2 - 1 is 3-smooth
[(0, 1, -2), (0, 1, 2), (3, 0, -3), (3, 0, 3), (3, 1, -5), (3, 1, 5), (4, 1, -7), (4, 1, 7), (5, 2, -17), (5, 2, 17)]
>>> sorted(diophantine(x**2 + 2**y - z**2), key=str)    # z**2 - x**2 = 2**y
[(-2**t_0 + 2**t_1, t_0 + t_1 + 2, 2**t_0 + 2**t_1), (0, 0, -1), (0, 0, 1), (2**t_0 - 2**t_1, t_0 + t_1 + 2, -2**t_0 - 2**t_1)]

In the last one ``t_0`` and ``t_1`` range over the nonnegative integers.
Two cancelling pairs, the numbers ``5, 11, 17, 35, 259`` with two
representations as ``2**x + 3**y`` (``259 = 2**8 + 3 = 2**4 + 3**5``)
and the family ``x = z``, ``y = w``:

>>> a, b, c, d = symbols('a b c d', integer=True, nonnegative=True)
>>> sorted(diophantine(2**a + 3**b - 2**c - 3**d), key=str)
[(1, 1, 2, 0), (1, 2, 3, 1), (2, 0, 1, 1), (3, 1, 1, 2), (3, 2, 4, 0), (3, 3, 5, 1), (4, 0, 3, 2), (4, 5, 8, 1), (5, 1, 3, 3), (8, 1, 4, 5), (t_0, t_1, t_0, t_1)]

``x**2 + z**2 = 5**n`` is ``x + z*I = unit*(1 + 2*I)**t_0*(1 - 2*I)**t_1``:

>>> first = sorted(diophantine(x**2 + z**2 - 5**n, syms=(x, z, n)), key=str)[0]
>>> first[2]
t_0 + t_1
>>> [v.subs({first[2].args[0]: 2, first[2].args[1]: 1}).expand() for v in first]
[5, -10, 3]

References
==========

.. [1] Cs. Bertók, L. Hajdu, *A Hasse-type principle for exponential
       Diophantine equations and its applications*, Mathematics of
       Computation 85 (2016), 849-860.
.. [2] T. Nagell, *The Diophantine equation x^2 + 7 = 2^n*, Arkiv för
       Matematik 4 (1961), 185-187.
.. [3] N. P. Smart, *The Algorithmic Resolution of Diophantine Equations*,
       Cambridge University Press, 1998.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from functools import lru_cache
from math import comb, gcd, isqrt
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import I, Integer, Rational
from sympy_extras.core.power import Pow, pow as power, sqrt
from sympy_extras.core.basic import preorder_traversal
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.ntheory import divisors, factorint, perfect_power, primerange
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.solvers.diophantine import _contradicts, diophantine
from sympy_extras.solvers.exponential_diophantine import (Bounds, ExponentFamily, ExponentialTerm, Exponents,
                                                          RationalPowerTerm,
                                                          _evaluate, _exponent_of, _integer_linear_solution,
                                                          _integer_roots, _order_of, _valuation, exponential_polynomial_roots,
                                                          power_sum_solutions, ramanujan_nagell)

__all__ = ['diop_exponential', 'has_exponential']

#: the values of the unknowns of a solution
Solution = tuple[Expr, ...]

#: how deep the residues of a polynomial are lifted looking for a
#: ``p``-adic obstruction
_LIFT_LEVELS = 200
#: the most residues kept while lifting
_LIFT_WIDTH = 4000


class _Term:
    """A term ``coefficient * prod_k y_k**degrees[k] * prod_k
    bases[k]**n_k * (-1)**(sum_k signs[k]*n_k)``."""

    def __init__(self, coefficient: Fraction, degrees: tuple[int, ...], bases: tuple[Fraction, ...],
                 signs: tuple[int, ...]) -> None:
        self.coefficient: Final[Fraction] = coefficient
        self.degrees: Final[tuple[int, ...]] = degrees
        self.bases: Final[tuple[Fraction, ...]] = bases
        self.signs: Final[tuple[int, ...]] = signs


def has_exponential(expr: Expr, unknowns: Sequence[Symbol]) -> bool:
    """Whether one of the ``unknowns`` occurs in an exponent of ``expr``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_exponential import has_exponential
    >>> x, y = symbols('x y')
    >>> has_exponential(2**x + y, [x, y]), has_exponential(x**2 + y, [x, y])
    (True, False)
    """
    wanted = set(unknowns)
    for node in preorder_traversal(expr):
        if isinstance(node, Pow) and node.exp.free_symbols & wanted:
            return True
    return False


def _linear_exponent(e: Expr, unknowns: Sequence[Symbol]) -> Optional[tuple[list[int], int]]:
    """The integer coefficients and constant of an exponent linear in the
    unknowns, ``None`` for another exponent."""
    try:
        poly = Poly(e, *unknowns)
    except BasePolynomialError:
        return None
    if poly.total_degree() > 1:
        return None
    d = len(unknowns)
    coefficients: list[int] = []
    for k in range(d):
        c = poly.coeff_monomial(tuple(1 if i == k else 0 for i in range(d)))
        if not isinstance(c, Integer):
            return None
        coefficients.append(c.p)
    constant = poly.coeff_monomial(tuple(0 for _ in range(d)))
    if not isinstance(constant, Integer):
        return None
    return coefficients, constant.p


def _parse(expr: Expr, unknowns: Sequence[Symbol]) -> Optional[list[_Term]]:
    """The terms of the expanded ``expr``, ``None`` when it is not a sum of
    products of rational numbers, positive integer powers of the unknowns
    and powers of rational numbers with exponents linear in the unknowns."""
    d = len(unknowns)
    index = {s: i for i, s in enumerate(unknowns)}
    terms: list[_Term] = []
    for term in Add.make_args(expr):
        coefficient = Fraction(1)
        degrees = [0]*d
        bases = [Fraction(1)]*d
        signs = [0]*d
        for factor in Mul.make_args(term):
            if isinstance(factor, Rational):
                coefficient *= Fraction(factor.p, factor.q)
                continue
            if isinstance(factor, Symbol) and factor in index:
                degrees[index[factor]] += 1
                continue
            if not isinstance(factor, Pow):
                return None
            base, exponent = factor.base, factor.exp
            if isinstance(base, Symbol) and base in index and isinstance(exponent, Integer) and exponent.p > 0:
                degrees[index[base]] += exponent.p
                continue
            if not isinstance(base, Rational) or base.p == 0:
                return None
            linear = _linear_exponent(exponent, unknowns)
            if linear is None:
                return None
            slopes, constant = linear
            value = Fraction(base.p, base.q)
            coefficient *= value**constant
            for k, a in enumerate(slopes):
                if a:
                    bases[k] *= abs(value)**a
                    if value < 0 and a % 2:
                        signs[k] ^= 1
        terms.append(_Term(coefficient, tuple(degrees), tuple(bases), tuple(signs)))
    return terms


def _bounds(symbol: Symbol) -> Bounds:
    """The range of an unknown from its assumptions."""
    low: Optional[int] = None
    high: Optional[int] = None
    if symbol.is_positive is True:
        low = 1
    elif symbol.is_nonnegative is True:
        low = 0
    if symbol.is_negative is True:
        high = -1
    elif symbol.is_nonpositive is True:
        high = 0
    return low, high


def _parameter(name: str, avoid: Sequence[Symbol], nonnegative: bool) -> Symbol:
    """A parameter of the families, with underscores appended while an
    unknown has the name."""
    taken = {s.name for s in avoid}
    while name in taken:
        name += '_'
    if nonnegative:
        return Symbol(name, integer=True, nonnegative=True)
    return Symbol(name, integer=True)


def _satisfies(value: Expr, symbol: Symbol) -> Optional[bool]:
    """Whether a value of a family meets the assumptions on its unknown
    for every value of the parameters: ``True``, ``False`` (for none), or
    ``None`` when the assumptions cannot decide."""
    if isinstance(value, Integer):
        return not _contradicts(value, symbol)
    pairs = [(symbol.is_positive, value.is_positive), (symbol.is_negative, value.is_negative),
             (symbol.is_nonnegative, value.is_nonnegative), (symbol.is_nonpositive, value.is_nonpositive),
             (symbol.is_even, value.is_even), (symbol.is_odd, value.is_odd), (symbol.is_zero, value.is_zero),
             (symbol.is_nonzero, value.is_nonzero)]
    result: Optional[bool] = True
    for required, actual in pairs:
        if required is not True:
            continue
        if actual is False:
            return False
        if actual is None:
            result = None
    return result


def _kept(solutions: set[Solution], unknowns: Sequence[Symbol]) -> set[Solution]:
    """The solutions which meet the assumptions on the unknowns;
    ``NotImplementedError`` for a family which meets them only in part."""
    kept: set[Solution] = set()
    for solution in solutions:
        verdicts = [_satisfies(v, s) for v, s in zip(solution, unknowns)]
        if any(v is False for v in verdicts):
            continue
        if any(v is None for v in verdicts):
            raise NotImplementedError('a family of solutions meets the assumptions on the unknowns only in part')
        kept.add(solution)
    return kept


def diop_exponential(eq: Expr, unknowns: Sequence[Symbol]) -> set[Solution]:
    """The integer solutions of ``eq = 0``, an equation with unknowns in
    exponents (see the module docstring for the shapes and conventions):
    a set of tuples of values in the order of ``unknowns``, the families
    in the parameters ``t, t_0, t_1, ...``.

    ``TypeError`` for an expression which is not a sum of products of
    rational numbers, powers of the unknowns and powers of rational numbers
    with exponents linear in the unknowns; ``ValueError`` when no unknown
    is in an exponent (:func:`diophantine` solves those);
    ``NotImplementedError`` for the shapes without a complete method.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_exponential import diop_exponential
    >>> x, y, z = symbols('x y z', integer=True)
    >>> sorted(diop_exponential(3**x + 4**y - 5**z, [x, y, z]))
    [(0, 1, 1), (2, 2, 2)]
    >>> diop_exponential(2**x + 2**y - 2**z, [x, y, z])
    {(t, t, t + 1)}
    >>> sorted(diop_exponential(3**x - 2**y - 1, [x, y]))
    [(1, 1), (2, 3)]
    """
    expr = expand(eq)
    terms = _parse(expr, unknowns)
    if terms is None:
        raise TypeError('an exponential Diophantine equation should be a sum of products of rational numbers, '
                        'powers of the unknowns and powers of rational numbers with exponents linear in the '
                        'unknowns: %s' % (expr,))
    if not any(b != 1 or s for t in terms for b, s in zip(t.bases, t.signs)):
        raise ValueError('no unknown in an exponent')
    bounds = [_bounds(s) for s in unknowns]
    return _without_covered_points(_kept(_solve(terms, list(unknowns), bounds), unknowns))


def _family_member(point: Solution, family: Solution) -> bool:
    """Whether the ``point`` is a member of the ``family``: its parameters
    are read off the values which are linear in one parameter."""
    parameters = sorted({s for v in family for s in v.free_symbols}, key=default_sort_key)
    values: dict[Symbol, Expr] = {}
    for v, target in zip(family, point):
        free = [p for p in parameters if p in v.free_symbols]
        if len(free) != 1 or free[0] in values or not isinstance(target, Integer):
            continue
        try:
            poly = Poly(v, free[0])
        except BasePolynomialError:
            continue
        a, b = poly.coeff_monomial((0,)), poly.coeff_monomial((1,))
        if poly.degree() != 1 or not isinstance(a, Integer) or not isinstance(b, Integer):
            continue
        if (target.p - a.p) % b.p:
            return False
        t = (target.p - a.p)//b.p
        if t < 0 and free[0].is_nonnegative:
            return False
        values[free[0]] = Integer(t)
    if set(values) != set(parameters):
        return False
    return all(expand(v.subs(values)) == target for v, target in zip(family, point))


def _without_covered_points(solutions: set[Solution]) -> set[Solution]:
    """The solutions without the points which a family contains, so that
    every solution is in one member of the answer where possible."""
    families = [s for s in solutions if any(v.free_symbols for v in s)]
    return {s for s in solutions if any(v.free_symbols for v in s)
            or not any(_family_member(s, family) for family in families)}


def _solve(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds]) -> set[Solution]:
    d = len(unknowns)
    terms = _collected(terms)
    exponents = {k for t in terms for k in range(d) if t.bases[k] != 1 or t.signs[k]}
    polynomial = {k for t in terms for k in range(d) if t.degrees[k]}
    if (polynomial or not exponents) and len(exponents | polynomial) < d:
        return _with_free_unknowns(terms, unknowns, bounds, sorted(exponents | polynomial))
    if not exponents:
        return _polynomial_solutions(terms, unknowns)
    signed = [k for k in sorted(exponents) if any(t.signs[k] for t in terms)]
    if signed:
        return _parity_split(terms, unknowns, bounds, signed[0])
    if exponents & polynomial:
        if d == 1:
            return _one_unknown(terms, bounds[0])
        raise NotImplementedError('an unknown both in an exponent and in a polynomial, with other unknowns')
    if not polynomial:
        return _sum_of_powers(terms, unknowns, bounds)
    if len(polynomial) == 1 and len(exponents) == 1:
        return _polynomial_and_power(terms, unknowns, bounds, polynomial.pop(), exponents.pop())
    if len(polynomial) == 1:
        return _polynomial_and_powers(terms, unknowns, bounds, polynomial.pop(), sorted(exponents))
    if len(polynomial) == 2 and len(exponents) == 1:
        return _form_and_power(terms, unknowns, bounds, sorted(polynomial), exponents.pop())
    raise NotImplementedError('no method for this exponential Diophantine equation')


def _ceil_div(a: int, b: int) -> int:
    return -((-a)//b)


def _collected(terms: Sequence[_Term]) -> list[_Term]:
    """The terms with like terms added, without the zero ones."""
    sums: dict[tuple[tuple[int, ...], tuple[Fraction, ...], tuple[int, ...]], Fraction] = {}
    for t in terms:
        key = (t.degrees, t.bases, t.signs)
        sums[key] = sums.get(key, Fraction(0)) + t.coefficient
    return [_Term(c, degrees, bases, signs) for (degrees, bases, signs), c in sums.items() if c]


def _polynomial_solutions(terms: list[_Term], unknowns: list[Symbol]) -> set[Solution]:
    """The equation without exponentials which the split by the parity
    leaves (``y**2 - 1`` in ``(-1)**x + y**2 = 2``), in unknowns which all
    occur."""
    if not unknowns:
        return set() if terms else {()}
    form = add(*[mul(Rational(t.coefficient.numerator, t.coefficient.denominator),
                     *[power(s, Integer(e)) for s, e in zip(unknowns, t.degrees) if e]) for t in terms])
    return diophantine(form, syms=unknowns)


def _with_free_unknowns(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds],
                        used: list[int]) -> set[Solution]:
    """The solutions in the unknowns ``used``, those which occur in the
    terms, with every value in the bounds for the others (they had the
    value 0 only: the bug of ``(-1)**x + 2**y - z**2 - 1``)."""
    reduced = [_Term(t.coefficient, tuple(t.degrees[k] for k in used), tuple(t.bases[k] for k in used),
                     tuple(t.signs[k] for k in used)) for t in terms]
    solutions = _solve(reduced, [unknowns[k] for k in used], [bounds[k] for k in used])
    taken = set(unknowns) | {s for solution in solutions for v in solution for s in v.free_symbols}
    choices: dict[int, list[Expr]] = {}
    for k in range(len(unknowns)):
        if k in used:
            continue
        low, high = bounds[k]
        if low is not None and high is not None:
            choices[k] = [Integer(v) for v in range(low, high + 1)]
            continue
        parameter = _parameter('n%d' % (len(choices) + 1), sorted(taken, key=default_sort_key),
                               low is not None or high is not None)
        taken.add(parameter)
        if low is not None:
            choices[k] = [add(Integer(low), parameter)]
        elif high is not None:
            choices[k] = [add(Integer(high), mul(Integer(-1), parameter))]
        else:
            choices[k] = [parameter]
    result: set[Solution] = set()
    for solution in solutions:
        values = dict(zip(used, solution))
        for free in product(*choices.values()):
            values.update(zip(choices, free))
            result.add(tuple(values[k] for k in range(len(unknowns))))
    return result


def _parity_split(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds], k: int) -> set[Solution]:
    """``n_k = 2*m + s``: ``(-b)**n_k = (-1)**s * b**s * (b**2)**m``, also
    in the powers of ``n_k`` (``(-2)**n = n**2`` lost 2 and 4)."""
    solutions: set[Solution] = set()
    # the unknown m: the assumptions on n_k are not assumptions on it
    halved = list(unknowns)
    halved[k] = _parameter('m', unknowns, False)
    for s in (0, 1):
        split: list[_Term] = []
        for t in terms:
            coefficient = t.coefficient*t.bases[k]**s*(-1)**(s*t.signs[k])
            bases = t.bases[:k] + (t.bases[k]**2,) + t.bases[k + 1:]
            signs = t.signs[:k] + (0,) + t.signs[k + 1:]
            degree = t.degrees[k]
            for j in range(degree + 1) if s else (degree,):
                degrees = t.degrees[:k] + (j,) + t.degrees[k + 1:]
                split.append(_Term(coefficient*comb(degree, j)*2**j, degrees, bases, signs))
        low, high = bounds[k]
        new_bounds = list(bounds)
        new_bounds[k] = (None if low is None else _ceil_div(low - s, 2), None if high is None else (high - s)//2)
        for solution in _solve(split, halved, new_bounds):
            value = expand(add(mul(Integer(2), solution[k]), Integer(s)))
            solutions.add(solution[:k] + (value,) + solution[k + 1:])
    return solutions


def _in_bounds(n: int, bounds: Bounds) -> bool:
    low, high = bounds
    return (low is None or n >= low) and (high is None or n <= high)


def _one_unknown(terms: list[_Term], bounds: Bounds) -> set[Solution]:
    """``sum p_i(n)*b_i**n = 0`` in one unknown."""
    polynomials: dict[Fraction, dict[int, Fraction]] = {}
    for t in terms:
        coefficients = polynomials.setdefault(t.bases[0], {})
        coefficients[t.degrees[0]] = coefficients.get(t.degrees[0], Fraction(0)) + t.coefficient
    exponential: list[ExponentialTerm] = []
    for base, coefficients in polynomials.items():
        top = max(coefficients)
        exponential.append(([coefficients.get(e, Fraction(0)) for e in range(top, -1, -1)], base))
    try:
        roots = exponential_polynomial_roots(exponential)
    except ValueError:
        raise NotImplementedError('the equation holds for every integer')
    return {(Integer(n),) for n in roots if _in_bounds(n, bounds)}


# ---------------------------------------------------------------------------
# sums of powers

def _sum_of_powers(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds]) -> set[Solution]:
    power_terms: list[RationalPowerTerm] = [(t.coefficient, t.bases) for t in terms]
    points, families = power_sum_solutions(power_terms, bounds)
    solutions: set[Solution] = {tuple(Integer(v) for v in p) for p in points}
    count = max((len(directions) for _, directions, _ in families), default=0)
    for offset, directions, nonnegative in families:
        names = ['t'] if count == 1 else ['t_%d' % j for j in range(count)]
        parameters = [_parameter(name, unknowns, nonnegative) for name in names[:len(directions)]]
        values: list[Expr] = []
        for k in range(len(unknowns)):
            values.append(add(Integer(offset[k]), *[mul(Integer(w[k]), p) for w, p in zip(directions, parameters)]))
        solutions.add(tuple(values))
    return solutions


# ---------------------------------------------------------------------------
# a polynomial equal to a power

#: a family ``x = start + step*t`` (``t >= 0``) with ``y`` in terms of
#: ``t``: ``(start, step, y)``; a point has ``step = 0``
_Progression = tuple[int, int, Expr]


def _residue_progressions(A: int, base: int, target: int, modulus: int) -> list[tuple[int, int]]:
    """The ``t >= 0`` with ``A*base**t = target`` modulo ``modulus``, as
    pairs ``(t0, step)``: ``t0`` alone for ``step = 0``, all the ``t0 +
    step*s`` (``s >= 0``) otherwise. The residues are eventually periodic:
    the first repeated one ends the preperiod."""
    modulus = abs(modulus)
    if modulus == 1:
        return [(0, 1)]
    seen: dict[int, int] = {}
    values: list[int] = []
    t, value = 0, A % modulus
    while value not in seen:
        seen[value] = t
        values.append(value)
        t, value = t + 1, value*base % modulus
    start, period = seen[value], t - seen[value]
    goal = target % modulus
    found = [(s, 0) for s in range(start) if values[s] == goal]
    found += [(s, period) for s in range(start, start + period) if values[s] == goal]
    return found


def _power_expression(coefficient: int, base: int, exponent: Expr) -> Expr:
    return mul(Integer(coefficient), power(Integer(base), exponent))


def _linear_families(alpha: int, beta: int, R: int, B: int, t: Symbol) -> list[_Progression]:
    """``alpha*y + beta = R*B**x``, ``x >= 0``: ``y = (R*B**x - beta)/alpha``
    is an integer in residue classes of ``x``."""
    result: list[_Progression] = []
    for x0, step in _residue_progressions(R, B, beta, alpha):
        if step == 0:
            result.append((x0, 0, Integer((R*B**x0 - beta)//alpha)))
            continue
        exponent = add(Integer(x0), mul(Integer(step), t))
        y = mul(Rational(1, alpha), add(_power_expression(R, B, exponent), Integer(-beta)))
        result.append((x0, step, expand(y)))
    return result


def _kth_root(n: int, k: int) -> Optional[int]:
    """The integer ``w >= 0`` with ``w**k = n``, ``None`` if there is none."""
    if n < 0:
        return None
    w = round(n**(1/k)) if n < 2**52 else None
    if w is not None:
        for candidate in (w - 1, w, w + 1):
            if candidate >= 0 and candidate**k == n:
                return candidate
        return None
    low, high = 0, 1 << (n.bit_length()//k + 1)
    while low < high:
        middle = (low + high)//2
        if middle**k < n:
            low = middle + 1
        else:
            high = middle
    return low if low**k == n else None


def _power_families(alpha: int, k: int, R: int, B: int, u: int, v: int, t: Symbol) -> list[_Progression]:
    """``alpha*(u*y + v)**k = R*B**x``, ``x >= 0`` (``alpha, R, u`` not
    zero, ``B >= 2``): ``R*B**x/alpha`` must be the ``k``-th power of an
    integer ``Y = u*y + v``. Beyond the ``x`` which clear the denominator
    this is periodic in ``x`` with the period ``P``, the least with ``B**P
    = beta**k``, and ``Y = sigma*w*beta**s`` along ``x = x0 + P*s``; then
    ``Y = v`` modulo ``u`` is periodic in ``s``."""
    found = perfect_power(B)
    root, e = found if found is not None else (B, 1)
    period = k//gcd(k, e)
    beta = root**(e*period//k)
    start = 0
    for p, a in factorint(abs(alpha)).items():
        excess = a - _valuation(R, p)
        if excess <= 0:
            continue
        if B % p:
            return []
        start = max(start, _ceil_div(excess, _valuation(B, p)))
    result: list[_Progression] = []

    def roots(value: Fraction) -> list[int]:
        if value.denominator != 1:
            return []
        n = value.numerator
        w = _kth_root(abs(n), k)
        if w is None or (n < 0 and k % 2 == 0):
            return []
        if k % 2:
            return [w if n >= 0 else -w]
        return [w, -w] if w else [0]

    for x in range(start):
        for Y in roots(Fraction(R*B**x, alpha)):
            if (Y - v) % u == 0:
                result.append((x, 0, Integer((Y - v)//u)))
    for x0 in range(start, start + period):
        for Y in roots(Fraction(R*B**x0, alpha)):
            for s0, step in _residue_progressions(Y, beta, v, u):
                if step == 0:
                    result.append((x0 + period*s0, 0, Integer((Y*beta**s0 - v)//u)))
                    continue
                exponent = add(Integer(s0), mul(Integer(step), t))
                y = mul(Rational(1, u), add(_power_expression(Y, beta, exponent), Integer(-v)))
                result.append((x0 + period*s0, period*step, expand(y)))
    return result


def _largest_valuation(P: Sequence[int], p: int) -> Optional[int]:
    """The largest ``v_p(P(y))`` over the integers ``y``, when it is finite
    (``P`` has no root in the ``p``-adic integers): the residues ``y``
    modulo ``p**j`` with ``P(y) = 0`` modulo ``p**j`` are lifted until
    there are none. ``None`` when they do not die out soon."""
    level = [0]
    j = 0
    coefficients = [Fraction(c) for c in P]
    while level:
        if j >= _LIFT_LEVELS or len(level) > _LIFT_WIDTH:
            return None
        modulus = p**(j + 1)
        lifted: list[int] = []
        for r in level:
            for digit in range(p):
                y = r + digit*p**j
                if int(_evaluate(coefficients, y)) % modulus == 0:
                    lifted.append(y)
        level = lifted
        j += 1
    return j - 1


def _shifted_power(P: Sequence[int]) -> Optional[tuple[int, int, int, Fraction]]:
    """``(a, u, v, g)`` with ``P(y) = a*(y + v/u)**k + g`` (``u > 0``,
    ``k = deg P``), ``None`` when ``P`` is not of this form: the shift is
    the root of the derivative of order ``k - 1``."""
    k = len(P) - 1
    a = P[0]
    rho = Fraction(-P[1], k*a)
    expanded = _shifted_power_coefficients(a, rho, k)
    if any(Fraction(c) != e for c, e in zip(P[:-1], expanded[:-1])):
        return None
    shift = -rho
    return a, shift.denominator, shift.numerator, _value_at(P, rho)


def _value_at(P: Sequence[int], value: Fraction) -> Fraction:
    total = Fraction(0)
    for c in P:
        total = total*value + c
    return total


def _shifted_power_coefficients(a: int, rho: Fraction, k: int) -> list[Fraction]:
    """The coefficients of ``a*(y - rho)**k``, highest degree first."""
    coefficients = [Fraction(a)]
    for _ in range(k):
        coefficients = [c - rho*previous for c, previous in zip(coefficients + [Fraction(0)],
                                                                [Fraction(0)] + coefficients)]
    return coefficients


def _thue_route(a: int, u: int, v: int, g: Fraction, k: int, R: int, B: int, t: Symbol) -> list[_Progression]:
    """``a*Y**k/u**k + g = R*B**x``, ``Y = u*y + v``, ``x >= 0``, ``k >=
    3``: with ``x = k*q + j``, ``(Y, W = B**q)`` solves the Thue equation
    ``a*Y**k - R*u**k*B**j*W**k = -g*u**k``."""
    m = g*u**k
    if m.denominator != 1:
        raise ArithmeticError('the constant of a shifted power is not integral')
    constant = int(m)
    if constant == 0:
        return _power_families(a, k, R*u**k, B, u, v, t)
    Y, W = Symbol('Y', integer=True), Symbol('W', integer=True)
    result: list[_Progression] = []
    for j in range(k):
        form = add(mul(Integer(a), power(Y, Integer(k))), mul(Integer(-R*u**k*B**j), power(W, Integer(k))),
                   Integer(constant))
        for solution in diophantine(form, syms=(Y, W)):
            if not all(isinstance(value, Integer) for value in solution):
                raise NotImplementedError('the Thue equation %s = 0 has infinitely many solutions' % (form,))
            y_value, w_value = [value.p for value in solution if isinstance(value, Integer)]
            q = _exponent_of(w_value, B) if w_value > 0 else None
            if q is not None and (y_value - v) % u == 0:
                result.append((k*q + j, 0, Integer((y_value - v)//u)))
    return result


def _nonnegative_exponents(P: list[int], R: int, B: int, t: Symbol) -> list[_Progression]:
    """The solutions ``x >= 0`` of ``P(y) = R*B**x`` (integer
    coefficients, ``R != 0``, ``B >= 2``, ``deg P >= 1``)."""
    degree = len(P) - 1
    if degree == 1:
        return _linear_families(P[0], P[1], R, B, t)
    for p in sorted(factorint(B)):
        top = _largest_valuation(P, p)
        if top is not None:
            # v_p(R) + x v_p(B) <= top
            limit = (top - _valuation(R, p))//_valuation(B, p)
            return [(x, 0, Integer(y)) for x in range(limit + 1)
                    for y in _integer_roots([Fraction(c) for c in P[:-1]] + [Fraction(P[-1] - R*B**x)])]
    if degree == 2:
        A, B1, C = P
        D, K = 4*A*C - B1*B1, 4*A*R
        if D == 0:
            return _power_families(1, 2, K, B, 2*A, B1, t)
        try:
            pairs = ramanujan_nagell(D, K, B)
        except ArithmeticError as error:
            raise NotImplementedError(str(error))
        result: list[_Progression] = []
        for X, x in pairs:
            for value in {X, -X}:
                if (value - B1) % (2*A) == 0:
                    result.append((x, 0, Integer((value - B1)//(2*A))))
        return result
    shifted = _shifted_power(P)
    if shifted is not None:
        a, u, v, g = shifted
        try:
            return _thue_route(a, u, v, g, degree, R, B, t)
        except ArithmeticError as error:
            raise NotImplementedError(str(error))
    raise NotImplementedError('no method for a polynomial of degree %d equal to a power' % degree)


def _finite_exponents(P: list[Fraction], r: Fraction, B: Fraction, xs: Sequence[int]) -> list[_Progression]:
    """The solutions of ``P(y) = r*B**x`` for the given values of ``x``."""
    result: list[_Progression] = []
    for x in xs:
        rhs = r*B**x
        shifted = P[:-1] + [P[-1] - rhs]
        for y in _integer_roots(shifted):
            result.append((x, 0, Integer(y)))
    return result


def _polynomial_power_solutions(P: list[Fraction], r: Fraction, B: Fraction, bounds: Bounds,
                                t: Symbol) -> list[_Progression]:
    """All the solutions of ``P(y) = r*B**x`` (``r != 0``, ``B > 0``, ``B
    != 1``) in the range of ``x``, as points and progressions of ``x``."""
    low, high = bounds
    if B < 1:
        # x -> -x
        flipped = _polynomial_power_solutions(P, r, 1/B, (None if high is None else -high,
                                                          None if low is None else -low), t)
        return [(-start, -step, y) for start, step, y in flipped]
    if low is not None and high is not None:
        return _finite_exponents(P, r, B, range(low, high + 1))
    scale = 1
    for c in P + [r]:
        scale = scale*c.denominator//gcd(scale, c.denominator)
    integral = [int(c*scale) for c in P]
    R = r*scale
    p, q = B.numerator, B.denominator
    # P(y)*scale is an integer, so is R*B**x: p**(-x) divides R for x < 0
    # and q**x divides R for x >= 0
    finite: list[int] = []
    x = -1
    while (R/Fraction(p)**(-x)).denominator == 1:
        finite.append(x)
        x -= 1
    if q > 1:
        x = 0
        while (R/Fraction(q)**x).denominator == 1:
            finite.append(x)
            x += 1
    result = _finite_exponents(P, r, B, [x for x in finite if _in_bounds(x, bounds)])
    if q > 1:
        return result
    if R.denominator != 1:
        raise ArithmeticError('the scaled coefficient is not an integer')
    for start, step, y in _nonnegative_exponents(integral, int(R), p, t):
        if step == 0:
            if _in_bounds(start, bounds):
                result.append((start, 0, y))
            continue
        # start + step*t >= low and <= high (high is None here)
        first = 0 if low is None or start >= low else _ceil_div(low - start, step)
        if first:
            result.append((start + step*first, step, expand(y.subs(t, add(t, Integer(first))))))
        else:
            result.append((start, step, y))
    return result


def _polynomial_and_power(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds], iy: int,
                          ix: int) -> set[Solution]:
    """``P(y) = r*B**x``: the terms without ``x`` make ``P``, the others
    one power of ``x`` with a constant coefficient."""
    polynomial: dict[int, Fraction] = {}
    powers: dict[Fraction, Fraction] = {}
    for term in terms:
        if term.bases[ix] == 1:
            polynomial[term.degrees[iy]] = polynomial.get(term.degrees[iy], Fraction(0)) + term.coefficient
        elif term.degrees[iy]:
            raise NotImplementedError('a product of a power and a polynomial in another unknown')
        else:
            powers[term.bases[ix]] = powers.get(term.bases[ix], Fraction(0)) - term.coefficient
    powers = {b: c for b, c in powers.items() if c}
    if len(powers) != 1:
        return _polynomial_and_powers(terms, unknowns, bounds, iy, [ix])
    (B, r), = powers.items()
    top = max(e for e, c in polynomial.items() if c)
    P = [polynomial.get(e, Fraction(0)) for e in range(top, -1, -1)]
    t = _parameter('t', unknowns, True)
    solutions: set[Solution] = set()
    for start, step, y in _polynomial_power_solutions(P, r, B, bounds[ix], t):
        values: list[Expr] = [Integer(0)]*len(unknowns)
        values[iy] = y
        values[ix] = Integer(start) if step == 0 else add(Integer(start), mul(Integer(step), t))
        solutions.add(tuple(values))
    return solutions


# ---------------------------------------------------------------------------
# a polynomial equal to a sum of powers

#: a term ``c * prod_k b_k**n_k`` of the side of the powers, with an integer
#: coefficient and integer bases (1 for an exponent which is absent)
_IntegralPowerTerm = tuple[int, tuple[int, ...]]

#: the periods of the exponents tried by the sieve of the values of a
#: polynomial
_VALUE_SIEVE_PERIODS: Final = (2, 4, 6, 8, 12, 16, 24, 36, 48, 60, 72, 120, 144, 180, 240, 360, 720)
#: the thresholds ``T`` of the sieve: the exponents below ``T`` are fixed
#: one at a time
_VALUE_SIEVE_THRESHOLDS: Final = (2, 3, 5)
#: the most residue vectors the sieve examines at one period
_VALUE_SIEVE_VECTORS: Final = 200000
#: the largest modulus ``q**e`` and the largest prime ``q`` of the sieve
_VALUE_SIEVE_MODULUS: Final = 4096
_VALUE_SIEVE_PRIME: Final = 400
#: the most residue classes of the exponents of a linear polynomial
_LINEAR_CLASSES: Final = 4096
#: the widest finite range of an exponent which is tried value by value
_FINITE_RANGE: Final = 2000


def _fixed_unknown(terms: Sequence[_Term], k: int, value: int) -> list[_Term]:
    """The terms with the ``k``-th unknown replaced by ``value`` and
    removed."""
    result: list[_Term] = []
    for t in terms:
        coefficient = t.coefficient*t.bases[k]**value*Fraction(value)**t.degrees[k]
        if t.signs[k] and value % 2:
            coefficient = -coefficient
        result.append(_Term(coefficient, t.degrees[:k] + t.degrees[k + 1:], t.bases[:k] + t.bases[k + 1:],
                            t.signs[:k] + t.signs[k + 1:]))
    return result


def _solve_fixed(terms: Sequence[_Term], unknowns: list[Symbol], bounds: list[Bounds], k: int,
                 value: int) -> set[Solution]:
    """The solutions with the ``k``-th unknown equal to ``value``."""
    if not _in_bounds(value, bounds[k]):
        return set()
    found = _solve(_fixed_unknown(terms, k, value), unknowns[:k] + unknowns[k + 1:], bounds[:k] + bounds[k + 1:])
    return {solution[:k] + (Integer(value),) + solution[k:] for solution in found}


def _negative_exponent_bound(terms: Sequence[_Term], exps: Sequence[int], k: int, scale: int,
                             known: dict[int, int]) -> Optional[int]:
    """A lower bound for the exponent ``n_k`` of ``P(y) = sum_i r_i prod_j
    b_ij**n_j`` (integer bases, ``scale`` times the coefficients integers,
    ``n_j >= known[j]``), or ``None``. ``P(y)`` is an integer, so at every
    prime ``p`` the sum of the powers has a nonnegative valuation: a term
    whose valuation is below ``0`` and below those of all the others
    cannot be. For a term in which only ``n_k`` has a base divisible by
    ``p``, its valuation ``v_p(c) + n_k v_p(b)`` is therefore at least
    ``min(0, lower bounds of the valuations of the other terms)``."""
    best: Optional[int] = None
    powered = [t for t in terms if any(t.bases[j] != 1 for j in exps)]
    for i, t in enumerate(powered):
        if t.bases[k] == 1:
            continue
        for p in factorint(t.bases[k].numerator):
            if any(t.bases[j].numerator % p == 0 for j in exps if j != k):
                continue
            floor_value: Optional[int] = 0
            for m, other in enumerate(powered):
                if m == i or floor_value is None:
                    continue
                lower = _valuation((other.coefficient*scale).numerator, p)
                for j in exps:
                    v = _valuation(other.bases[j].numerator, p)
                    if not v:
                        continue
                    if j not in known:
                        floor_value = None
                        break
                    lower += known[j]*v
                if floor_value is not None:
                    floor_value = min(floor_value, lower)
            if floor_value is None:
                continue
            c = t.coefficient*scale
            bound = _ceil_div(floor_value - _valuation(c.numerator, p), _valuation(t.bases[k].numerator, p))
            best = bound if best is None else max(best, bound)
    return best


#: a tie of the valuations of two terms at a prime: ``n_a = a0 + alpha*t``
#: and ``n_b = b0 + beta*t`` for an integer ``t`` (``a == b``: ``n_a = a0``)
_Tie = tuple[int, int, int, int, int, int]


def _tie_cases(terms: Sequence[_Term], exps: Sequence[int], k: int, scale: int
               ) -> Optional[tuple[dict[int, int], list[_Tie]]]:
    """When no bound of :func:`_negative_exponent_bound` applies to
    ``n_k``: a prime ``p`` of a base of ``n_k`` for which every term with a
    base divisible by ``p`` has one such base only, ``v_p`` of the term
    ``v_p(c_i) + n_(k_i) v_i``. The sum of these terms is ``p``-integral,
    so either all their valuations are at least 0 (lower bounds for the
    ``n_(k_i)``), or the least valuation, below 0, is that of two terms
    (a linear equation in two exponents, or a value of one). The bounds of
    the first case and the ties of the second; ``None`` when no prime
    serves."""
    powered = [t for t in terms if any(t.bases[j] != 1 for j in exps)]
    candidates = sorted({p for t in powered if t.bases[k] != 1 for p in factorint(t.bases[k].numerator)})
    for p in candidates:
        group: list[tuple[int, int, int]] = []
        usable = True
        for t in powered:
            divisible = [j for j in exps if t.bases[j].numerator % p == 0]
            if not divisible:
                continue
            if len(divisible) > 1:
                usable = False
                break
            j = divisible[0]
            group.append((j, _valuation((t.coefficient*scale).numerator, p), _valuation(t.bases[j].numerator, p)))
        if not usable:
            continue
        lower: dict[int, int] = {}
        for j, c, v in group:
            bound = _ceil_div(-c, v)
            lower[j] = max(lower.get(j, bound), bound)
        ties: list[_Tie] = []
        for i1 in range(len(group)):
            for i2 in range(i1 + 1, len(group)):
                (a, ca, va), (b, cb, vb) = group[i1], group[i2]
                if a == b:
                    if va == vb:
                        if ca == cb:
                            usable = False
                        continue
                    if (cb - ca) % (va - vb) == 0:
                        ties.append((a, a, (cb - ca)//(va - vb), 0, 0, 0))
                    continue
                # ca + va*n_a = cb + vb*n_b
                g = gcd(va, vb)
                if (cb - ca) % g:
                    continue
                u, w = _bezout(va//g, vb//g)
                q = (cb - ca)//g
                # va*(q u) - vb*(-q w) = cb - ca
                ties.append((a, b, q*u, vb//g, -q*w, va//g))
        if usable:
            return lower, ties
    return None


def _solve_on_tie(terms: Sequence[_Term], unknowns: list[Symbol], bounds: list[Bounds], tie: _Tie
                  ) -> set[Solution]:
    """The solutions with ``n_a = a0 + alpha*t`` and ``n_b = b0 + beta*t``
    for an integer ``t`` (a new unknown in place of ``n_a``, ``n_b``
    removed), or with ``n_a = a0`` when ``a == b``."""
    a, b, a0, alpha, b0, beta = tie
    if a == b:
        return _solve_fixed(terms, unknowns, bounds, a, a0)
    joined: list[_Term] = []
    for t in terms:
        coefficient = t.coefficient*t.bases[a]**a0*t.bases[b]**b0
        bases = list(t.bases)
        bases[a] = t.bases[a]**alpha*t.bases[b]**beta
        joined.append(_Term(coefficient, tuple(v for j, v in enumerate(t.degrees) if j != b),
                            tuple(v for j, v in enumerate(bases) if j != b),
                            tuple(v for j, v in enumerate(t.signs) if j != b)))
    low: Optional[int] = None
    high: Optional[int] = None
    for start, step, (lo, hi) in ((a0, alpha, bounds[a]), (b0, beta, bounds[b])):
        if lo is not None:
            value = _ceil_div(lo - start, step)
            low = value if low is None else max(low, value)
        if hi is not None:
            value = (hi - start)//step
            high = value if high is None else min(high, value)
    if low is not None and high is not None and low > high:
        return set()
    t_symbol = Symbol('_t', integer=True)
    rest_unknowns = [t_symbol if j == a else s for j, s in enumerate(unknowns) if j != b]
    rest_bounds = [(low, high) if j == a else v for j, v in enumerate(bounds) if j != b]
    solutions: set[Solution] = set()
    for found in _solve(joined, rest_unknowns, rest_bounds):
        values = list(found)
        t_value = values[a if a < b else a - 1]
        n_a = expand(add(Integer(a0), mul(Integer(alpha), t_value)))
        n_b = expand(add(Integer(b0), mul(Integer(beta), t_value)))
        values[a if a < b else a - 1] = n_a
        values.insert(b, n_b)
        solutions.add(tuple(values))
    return solutions


@lru_cache(maxsize=4096)
def _polynomial_values(P: tuple[int, ...], modulus: int) -> frozenset[int]:
    """The values of the polynomial ``P`` (highest degree first) modulo
    ``modulus``."""
    values: set[int] = set()
    for y in range(modulus):
        total = 0
        for c in P:
            total = (total*y + c) % modulus
        values.add(total)
    return frozenset(values)


class _ValueModulus:
    """A modulus ``q**e`` of the sieve of the values of a polynomial: the
    terms which do not vanish modulo it with the powers of their bases,
    and the values of the polynomial."""

    def __init__(self, modulus: int, values: frozenset[int], tables: list[tuple[int, list[tuple[int, list[int]]]]]
                 ) -> None:
        self.modulus: Final[int] = modulus
        self.values: Final[frozenset[int]] = values
        self.tables: Final[list[tuple[int, list[tuple[int, list[int]]]]]] = tables

    def allows(self, residues: Sequence[int]) -> bool:
        """Whether the sum of the powers can be a value of the polynomial
        modulo :attr:`modulus` for exponents with these residues."""
        total = 0
        for c, tables in self.tables:
            value = c
            for k, table in tables:
                value = value*table[residues[k] % len(table)]
            total += value
        return total % self.modulus in self.values


def _value_moduli(P: Sequence[int], power_terms: Sequence[_IntegralPowerTerm], threshold: int,
                  period: int) -> list[_ValueModulus]:
    """For each prime ``q`` the largest modulus ``q**e`` at which the
    powers are periodic with a period dividing ``period``, once every
    exponent is at least ``threshold`` (a term with a base divisible by
    ``q`` must vanish modulo ``q**e``), and at which the polynomial does
    not take every value; the most selective first."""
    result: list[_ValueModulus] = []
    for q in primerange(2, _VALUE_SIEVE_PRIME):
        best: Optional[_ValueModulus] = None
        e = 1
        while q**e <= _VALUE_SIEVE_MODULUS:
            modulus = q**e
            tables: list[tuple[int, list[tuple[int, list[int]]]]] = []
            usable = True
            for c, bases in power_terms:
                divisible = [k for k, b in enumerate(bases) if b != 1 and b % q == 0]
                if divisible:
                    if _valuation(c, q) + threshold*sum(_valuation(bases[k], q) for k in divisible) >= e:
                        continue
                    usable = False
                    break
                if c % modulus == 0:
                    continue
                powers: list[tuple[int, list[int]]] = []
                for k, b in enumerate(bases):
                    if b == 1:
                        continue
                    order = _order_of(b % modulus, q, e)
                    if period % order:
                        usable = False
                        break
                    powers.append((k, [pow(b, i, modulus) for i in range(order)]))
                if not usable:
                    break
                tables.append((c % modulus, powers))
            if usable:
                values = _polynomial_values(tuple(P), modulus)
                if len(values) < modulus:
                    best = _ValueModulus(modulus, values, tables)
            e += 1
        if best is not None:
            result.append(best)
    result.sort(key=lambda m: len(m.values)/m.modulus)
    return result


def _value_sieve(P: Sequence[int], power_terms: Sequence[_IntegralPowerTerm], threshold: int,
                 acceptable: set[tuple[int, ...]]) -> Optional[set[tuple[int, ...]]]:
    """The parities of the exponents ``n >= threshold`` at which ``P(y) =
    sum_i c_i prod_k b_ik**n_k`` is possible modulo every modulus of the
    sieve, when all of them are ``acceptable``; ``None`` when no period of
    :data:`_VALUE_SIEVE_PERIODS` shows it. The residues of the powers
    modulo ``q**e`` depend only on the exponents modulo the period, so a
    residue vector of the exponents which fails at one modulus has no
    solution (the sieve of Bertók and Hajdu [1]_ with the values of a
    polynomial in place of zero)."""
    d = len(power_terms[0][1])
    for period in _VALUE_SIEVE_PERIODS:
        if period**d > _VALUE_SIEVE_VECTORS:
            break
        moduli = _value_moduli(P, power_terms, threshold, period)
        if not moduli:
            continue
        survivors: set[tuple[int, ...]] = set()
        accepted = True
        for residues in product(range(period), repeat=d):
            if all(m.allows(residues) for m in moduli):
                parity = tuple(r % 2 for r in residues)
                if parity not in acceptable:
                    accepted = False
                    break
                survivors.add(parity)
        if accepted:
            return survivors
    return None


def _integer_power(value: Fraction) -> int:
    if value.denominator != 1:
        raise ArithmeticError('a power which should be an integer is not')
    return value.numerator


def _power_sum_value(power_terms: Sequence[_IntegralPowerTerm], n: Sequence[int]) -> int:
    total = 0
    for c, bases in power_terms:
        value = c
        for b, e in zip(bases, n):
            value *= b**e
        total += value
    return total


def _linear_classes(alpha: int, beta: int, power_terms: Sequence[_IntegralPowerTerm], d: int,
                    parameters: Sequence[Symbol]) -> list[tuple[Expr, tuple[Expr, ...]]]:
    """``alpha*y + beta = sum_i c_i prod_k b_ik**n_k``, ``n >= 0``: ``y``
    is an integer when the sum is ``beta`` modulo ``alpha``; the powers of
    every base modulo ``alpha`` are periodic from a preperiod on, so this
    holds in classes ``n_k = start + step*t_k`` (``t_k >= 0``), or at
    single values (``step = 0``). The pairs ``(y, n)``."""
    modulus = abs(alpha)
    classes: list[list[tuple[int, int]]] = []
    for k in range(d):
        pre, period = 0, 1
        for _, bases in power_terms:
            if bases[k] == 1:
                continue
            p0, p1 = _eventual_period(bases[k], modulus)
            pre, period = max(pre, p0), period*p1//gcd(period, p1)
        classes.append([(v, 0) for v in range(pre)] + [(v, period) for v in range(pre, pre + period)])
    total = 1
    for c in classes:
        total *= len(c)
    if total > _LINEAR_CLASSES:
        raise NotImplementedError('too many residue classes of the exponents')
    result: list[tuple[Expr, tuple[Expr, ...]]] = []
    for choice in product(*classes):
        if (_power_sum_value(power_terms, [start for start, _ in choice]) - beta) % modulus:
            continue
        exponents = tuple(Integer(start) if step == 0 else add(Integer(start), mul(Integer(step), parameter))
                          for (start, step), parameter in zip(choice, parameters))
        powers = [mul(Integer(c), *[power(Integer(b), e) for b, e in zip(bases, exponents) if b != 1])
                  for c, bases in power_terms]
        y = expand(mul(Rational(1, alpha), add(*powers, Integer(-beta))))
        result.append((y, exponents))
    return result


#: the side of the powers after completing the square, ``Y**2 = sum_j
#: c_j prod_k b_jk**n_k`` (a constant has the bases 1), and how ``y`` is
#: recovered: ``y = (Y - shift)/divisor``
_CompletedSquare = tuple[list[_IntegralPowerTerm], int, int]


def _completed_square(P: Sequence[int], power_terms: Sequence[_IntegralPowerTerm]) -> _CompletedSquare:
    """``A*y**2 + B*y + C = S`` as ``Y**2 = A*S - A*C`` with ``Y = A*y``
    when ``B = 0``, as ``Y**2 = 4*A*S + B**2 - 4*A*C`` with ``Y = 2*A*y +
    B`` otherwise."""
    A, B, C = P
    d = len(power_terms[0][1])
    factor, constant, shift, divisor = (A, -A*C, 0, A) if B == 0 else (4*A, B*B - 4*A*C, B, 2*A)
    merged: dict[tuple[int, ...], int] = {}
    for c, bases in power_terms:
        merged[bases] = merged.get(bases, 0) + factor*c
    ones = tuple(1 for _ in range(d))
    merged[ones] = merged.get(ones, 0) + constant
    return [(c, bases) for bases, c in merged.items() if c], shift, divisor


def _class_coefficient(term: _IntegralPowerTerm, parity: Sequence[int]) -> int:
    """The coefficient of a term with ``n_k = 2*m_k + parity_k``, as a
    term in the ``m_k`` with the bases squared."""
    c, bases = term
    for b, s in zip(bases, parity):
        c *= b**s
    return c


def _square_root(n: int) -> Optional[int]:
    if n <= 0:
        return None
    return _kth_root(n, 2)


def _factorable(rhs: Sequence[_IntegralPowerTerm], parity: Sequence[int]) -> Optional[int]:
    """The index of a term of ``Y**2 = rhs`` which is a nonzero square in
    the parity class, when ``rhs`` has two terms; ``None`` otherwise."""
    if len(rhs) != 2:
        return None
    for j, term in enumerate(rhs):
        if _square_root(_class_coefficient(term, parity)) is not None:
            return j
    return None


def _y_value(Y: int, shift: int, divisor: int) -> Optional[int]:
    if (Y - shift) % divisor:
        return None
    return (Y - shift)//divisor


def _coprime_cases(primes: Sequence[int], u: int, v_bases: tuple[int, ...], in_v: Sequence[int]
                   ) -> list[dict[int, int]]:
    """The cases of the exponents ``e_p`` and ``g_p`` of ``Y - V`` and ``Y +
    V`` (the unknowns ``len(in_v) + i`` and ``len(in_v) + len(primes) +
    i`` of :func:`_factored_class`, separate case): a prime ``p`` which
    divides no base of ``V = u prod b_k**m_k`` divides both factors at most
    to the power ``v_p(2 u)`` (it divides their difference ``2 V``), so
    that ``e_p = k`` or ``g_p = k`` for some ``k <= v_p(2 u)``. Each case
    fixes one unknown at each such prime: the S-unit equations have fewer
    unknowns (``2**x*3**y*5**z + 1 = w**2`` is sixteen equations in three
    unknowns and not one in six)."""
    nv, count = len(in_v), len(primes)
    choices: list[list[tuple[int, int]]] = []
    for i, p in enumerate(primes):
        if any(v_bases[k] % p == 0 for k in in_v):
            continue
        top = _valuation(2*u, p)
        choices.append([(nv + i, k) for k in range(top + 1)] + [(nv + count + i, k) for k in range(top + 1)])
    return [dict(choice) for choice in product(*choices)]


def _fixed_power_sum_solutions(terms: Sequence[RationalPowerTerm], count: int, fixed: dict[int, int]
                               ) -> tuple[set[Exponents], list[ExponentFamily]]:
    """:func:`~sympy_extras.solvers.exponential_diophantine.power_sum_solutions`
    for unknowns ``>= 0`` with the unknowns of ``fixed`` set to their
    values (removed from the equation, put back in the solutions)."""
    keep = [k for k in range(count) if k not in fixed]
    reduced: list[RationalPowerTerm] = []
    for c, bases in terms:
        coefficient = c
        for k, value in fixed.items():
            coefficient *= bases[k]**value
        reduced.append((coefficient, tuple(bases[k] for k in keep)))
    if not keep:
        return ({tuple(fixed[k] for k in range(count))} if sum(c for c, _ in reduced) == 0 else set()), []
    points, lines = power_sum_solutions(reduced, [(0, None)]*len(keep))

    def full(vector: Sequence[int], filled: bool) -> Exponents:
        values = [fixed[k] if filled and k in fixed else 0 for k in range(count)]
        for k, v in zip(keep, vector):
            values[k] = v
        return tuple(values)

    return ({full(point, True) for point in points},
            [(full(offset, True), tuple(full(w, False) for w in directions), flag) for offset, directions, flag in lines])


def _factored_class(P: Sequence[int], power_terms: Sequence[_IntegralPowerTerm], square: _CompletedSquare,
                    parity: tuple[int, ...], parameter: Symbol) -> list[tuple[Expr, tuple[Expr, ...]]]:
    """The solutions ``(y, n)`` with ``n = parity`` modulo 2 of ``Y**2 =
    V**2 + W``, the term ``V**2 = u**2 prod_k b_k**(2 m_k)`` a square in
    the class (``n_k = 2*m_k + parity_k``): ``(Y - V)*(Y + V) = W``. With
    ``S`` the primes of the bases of ``W`` and ``r`` the part of its
    coefficient prime to them, ``Y - V = sigma*delta*prod_(p in S)
    p**e_p`` with ``delta`` dividing ``r``, and ``Y + V = W/(Y - V)``;
    their difference ``2 V`` is a three-term S-unit equation, solved by
    :func:`~sympy_extras.solvers.exponential_diophantine.power_sum_solutions`.
    When ``V`` and ``W`` have no exponent in common, ``Y + V =
    sigma*(+-r/delta)*prod p**g_p`` with ``g_p`` independent of ``e_p``
    (the exponents of ``W`` are recovered from ``e_p + g_p``), so that
    the congruences see that ``Y - V`` and ``Y + V`` have no large common
    factor, and at a prime which divides no base of ``V`` one of ``e_p``,
    ``g_p`` is at most ``v_p(2 u)`` (:func:`_coprime_cases`); otherwise
    the unknowns are the ``m_k`` and the ``e_p``. A
    half-line of solutions of the S-unit equation (bases of one prime,
    ``y**2 = 2**x + 2**z``) is a family in ``parameter >= 0`` when ``y =
    ±Y``. The pairs ``(y, n)``."""
    rhs, shift, divisor = square
    d = len(parity)
    j = _factorable(rhs, parity)
    if j is None:
        raise ArithmeticError('the class is not factorable')
    u = _square_root(_class_coefficient(rhs[j], parity))
    if u is None:
        raise ArithmeticError('the class is not factorable')
    v_bases = rhs[j][1]
    other = rhs[1 - j]
    w = _class_coefficient(other, parity)
    w_bases = tuple(b*b for b in other[1])
    primes = sorted({p for b in other[1] if b != 1 for p in factorint(b)})
    r = abs(w)
    for p in primes:
        r //= p**_valuation(w, p)
    in_v = [k for k in range(d) if v_bases[k] != 1]
    in_w = [k for k in range(d) if w_bases[k] != 1]
    separate = not set(in_v) & set(in_w)
    e_count = len(primes)
    one = Fraction(1)
    solutions: set[tuple[int, tuple[int, ...]]] = set()
    families: list[tuple[Expr, tuple[Expr, ...]]] = []
    rows = [[2*_valuation(other[1][k], p) for k in in_w] for p in primes]
    for delta in divisors(r):
        for sigma in (1, -1):
            # d1 = sigma*delta*prod p**e_p, d2 = W/d1, d2 - d1 - 2 V = 0
            terms: list[RationalPowerTerm]
            if separate:
                # unknowns: m_k (k in V), e_p, g_p
                sign = sigma if w > 0 else -sigma
                ones = tuple(one for _ in in_v)
                terms = [(Fraction(sign*r, delta), ones + tuple(one for _ in primes) + tuple(Fraction(p) for p in primes)),
                         (Fraction(-sigma*delta), ones + tuple(Fraction(p) for p in primes) + tuple(one for _ in primes)),
                         (Fraction(-2*u), tuple(Fraction(v_bases[k]) for k in in_v) + tuple(one for _ in range(2*e_count)))]
                count = len(in_v) + 2*e_count
            else:
                # unknowns: m_k (all k), e_p
                terms = [(Fraction(w, sigma*delta), tuple(Fraction(b) for b in w_bases) + tuple(one/p for p in primes)),
                         (Fraction(-sigma*delta), tuple(one for _ in range(d)) + tuple(Fraction(p) for p in primes)),
                         (Fraction(-2*u), tuple(Fraction(b) for b in v_bases) + tuple(one for _ in primes))]
                count = d + e_count
            points: set[Exponents] = set()
            lines: set[ExponentFamily] = set()
            for fixed in (_coprime_cases(primes, u, v_bases, in_v) if separate else [{}]):
                found_points, found_lines = _fixed_power_sum_solutions(terms, count, fixed)
                points |= found_points
                lines.update(found_lines)
            for offset, directions, nonnegative in sorted(lines):
                if not separate or len(directions) != 1 or not nonnegative:
                    raise NotImplementedError('a square equal to a sum of powers with infinitely many solutions')
                families += _factored_family(P, power_terms, (sigma*delta, u, w, v_bases), (primes, rows, in_v, in_w),
                                             (offset, directions[0]), parity, square, parameter)
            for point in points:
                m: list[int]
                if separate:
                    e = point[len(in_v):len(in_v) + e_count]
                    g = point[len(in_v) + e_count:]
                    # 2*sum_k v_p(b_k) m_k = e_p + g_p - v_p(w) for k in W
                    values = [ep + gp - _valuation(w, p) for p, ep, gp in zip(primes, e, g)]
                    found = _integer_linear_solution(rows, values) if in_w else ([], [])
                    if found is None:
                        continue
                    particular, kernel = found
                    if kernel:
                        raise NotImplementedError('a power of dependent bases equal to a product of factors')
                    if any(v < 0 for v in particular):
                        continue
                    m = [0]*d
                    for k, v in zip(in_v, point[:len(in_v)]):
                        m[k] = v
                    for k, v in zip(in_w, particular):
                        m[k] = v
                else:
                    m, e = list(point[:d]), point[d:]
                d1 = sigma*delta
                for p, ep in zip(primes, e):
                    d1 *= p**ep
                W = Fraction(w)
                for b, mk in zip(w_bases, m):
                    W *= b**mk
                d2 = W/d1
                if d2.denominator != 1:
                    continue
                V = u
                for b, mk in zip(v_bases, m):
                    V *= b**mk
                if d2 - d1 != 2*V:
                    continue
                n = tuple(2*mk + s for mk, s in zip(m, parity))
                for Y in (d1 + V, -(d1 + V)):
                    y = _y_value(Y, shift, divisor)
                    if y is not None and _value_at(P, Fraction(y)) == _power_sum_value(power_terms, n):
                        solutions.add((y, n))
    points_found: list[tuple[Expr, tuple[Expr, ...]]] = [(Integer(y), tuple(Integer(v) for v in n))
                                                         for y, n in sorted(solutions)]
    return points_found + families


#: the factorisation of a class: ``sigma*delta``, ``u``, ``w`` and the bases
#: of ``V``; the primes ``S``, the rows ``2 v_p(b_k)`` of the exponents of
#: ``W``, and the exponents of ``V`` and of ``W``
_Factorisation = tuple[int, int, int, tuple[int, ...]]
_FactorShape = tuple[list[int], list[list[int]], list[int], list[int]]


def _factored_family(P: Sequence[int], power_terms: Sequence[_IntegralPowerTerm], factorisation: _Factorisation,
                     shape: _FactorShape, line: tuple[Exponents, Exponents], parity: tuple[int, ...],
                     square: _CompletedSquare, parameter: Symbol) -> list[tuple[Expr, tuple[Expr, ...]]]:
    """The family of :func:`_factored_class` along the half-line ``offset
    + t*direction`` (``t >= 0``) of the S-unit equation in ``(m_V, e,
    g)``: the exponents ``m_W`` from ``e + g`` (affine in ``t``),
    ``Y = d1 + V`` a sum of powers with exponents affine in ``t``."""
    signed_delta, u, w, v_bases = factorisation
    primes, rows, in_v, in_w = shape
    offset, direction = line
    _, shift, divisor = square
    if shift or abs(divisor) != 1:
        raise NotImplementedError('a multiple of a square equal to a sum of powers with infinitely many solutions')
    d = len(parity)
    e_count = len(primes)
    nv = len(in_v)
    m0, m1 = [0]*d, [0]*d
    for k, a, b in zip(in_v, offset[:nv], direction[:nv]):
        m0[k], m1[k] = a, b
    if in_w:
        start = _integer_linear_solution(rows, [offset[nv + i] + offset[nv + e_count + i] - _valuation(w, p)
                                                for i, p in enumerate(primes)])
        step = _integer_linear_solution(rows, [direction[nv + i] + direction[nv + e_count + i]
                                               for i in range(e_count)])
        if start is None or step is None:
            return []
        if start[1] or step[1]:
            raise NotImplementedError('a power of dependent bases equal to a product of factors')
        for k, a, b in zip(in_w, start[0], step[0]):
            m0[k], m1[k] = a, b
    if any(a < 0 or b < 0 for a, b in zip(m0, m1)):
        raise NotImplementedError('a family of exponents which leaves the range')

    def affine(a: int, b: int) -> Expr:
        return add(Integer(a), mul(Integer(b), parameter))

    d1 = mul(Integer(signed_delta), *[power(Integer(p), affine(offset[nv + i], direction[nv + i]))
                                      for i, p in enumerate(primes)])
    V = mul(Integer(u), *[power(Integer(b), affine(m0[k], m1[k])) for k, b in enumerate(v_bases) if b != 1])
    n = tuple(expand(affine(2*a + s, 2*b)) for a, b, s in zip(m0, m1, parity))
    result: list[tuple[Expr, tuple[Expr, ...]]] = []
    for sign in (1, -1):
        y = expand(mul(Integer(sign*divisor), add(d1, V)))
        # the family solves the equation (an exact check at a few values)
        for t in range(4):
            yt = y.subs(parameter, Integer(t))
            nt = [v.subs(parameter, Integer(t)) for v in n]
            if not isinstance(yt, Integer) or not all(isinstance(v, Integer) for v in nt):
                raise ArithmeticError('a family of a factorisation is not integral')
            if _value_at(P, Fraction(yt.p)) != _power_sum_value(power_terms, [v.p for v in nt if isinstance(v, Integer)]):
                raise ArithmeticError('a family of a factorisation does not solve the equation')
        result.append((y, n))
    return result


def _square_classes(power_terms: Sequence[_IntegralPowerTerm], square: _CompletedSquare, d: int,
                    parameters: Sequence[Symbol]) -> list[tuple[Expr, tuple[Expr, ...]]]:
    """``Y**2 = c prod_k b_k**n_k`` (one term): in each parity class ``n_k
    = 2*m_k + s_k`` with ``c prod_k b_k**s_k = u**2``, ``Y = ±u prod_k
    b_k**m_k`` for every ``m >= 0``; ``y = Y/divisor`` must be an integer
    (only ``divisor = ±1`` gives families here)."""
    rhs, shift, divisor = square
    (c, bases), = rhs
    if abs(divisor) != 1 or shift:
        raise NotImplementedError('a multiple of a square equal to a product of powers')
    result: list[tuple[Expr, tuple[Expr, ...]]] = []
    for parity in product((0, 1), repeat=d):
        u = _square_root(_class_coefficient((c, bases), parity))
        if u is None:
            continue
        exponents = tuple(add(Integer(s), mul(Integer(2), parameter)) for s, parameter in zip(parity, parameters))
        Y = mul(Integer(u), *[power(Integer(b), parameter) for b, parameter in zip(bases, parameters)])
        for sign in (1, -1):
            result.append((expand(mul(Integer(sign*divisor), Y)), exponents))
    return result


def _valuation_classes(rhs: Sequence[_IntegralPowerTerm], d: int, p: int
                       ) -> Optional[tuple[set[tuple[int, ...]], list[_Tie]]]:
    """The parity classes of the exponents (``n >= 0``) which the
    ``p``-adic valuation excludes from ``Y**2 = sum_j c_j prod_k
    b_jk**n_k``, and the ties to be solved apart. When every term has at
    most one exponent whose base ``p`` divides, its valuation is
    ``v_p(c_j) + n_(k_j) v_j``; where one term has the least valuation,
    that is the valuation of ``Y**2``, an even number, a condition on the
    parity of ``n_(k_j)``; a class in which no term may be the least is
    left only with the ties, where two valuations are equal (a line of two
    exponents, or a value of one). ``None`` when a term has two such
    exponents or two valuations are always equal (``2**x + 2**z = y**2``:
    the class of odd ``x`` and ``z`` holds only ``x = z``)."""
    shapes: list[tuple[Optional[int], int, int]] = []
    for c, bases in rhs:
        divisible = [k for k in range(d) if bases[k] != 1 and bases[k] % p == 0]
        if len(divisible) > 1:
            return None
        if divisible:
            k = divisible[0]
            shapes.append((k, _valuation(c, p), _valuation(bases[k], p)))
        else:
            shapes.append((None, _valuation(c, p), 0))
    if all(k is None for k, _, _ in shapes):
        return None
    ties: list[_Tie] = []
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            (a, ca, va), (b, cb, vb) = shapes[i], shapes[j]
            if a is None and b is None:
                if ca == cb:
                    return None
                continue
            if a is None or b is None or a == b:
                # one exponent: ca + va*n = cb + vb*n (an absent exponent has v = 0)
                unknown = a if a is not None else b
                if unknown is None:
                    continue
                slope = va - vb if a == b else (va if a is not None else -vb)
                if slope == 0:
                    if ca == cb:
                        return None
                    continue
                if (cb - ca) % slope == 0 and (cb - ca)//slope >= 0:
                    ties.append((unknown, unknown, (cb - ca)//slope, 0, 0, 0))
                continue
            g = gcd(va, vb)
            if (cb - ca) % g:
                continue
            u, w = _bezout(va//g, vb//g)
            q = (cb - ca)//g
            ties.append((a, b, q*u, vb//g, -q*w, va//g))
    excluded: set[tuple[int, ...]] = set()
    for parity in product((0, 1), repeat=d):
        if not any((c + (parity[k]*v if k is not None else 0)) % 2 == 0 for k, c, v in shapes):
            excluded.add(parity)
    return excluded, ties


def _polynomial_and_powers(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds], iy: int,
                           exps: list[int]) -> set[Solution]:
    """``P(y) = sum_i r_i prod_k b_ik**n_k``, a polynomial in one unknown
    equal to a sum of powers of integers in other unknowns:

    * the negative exponents are bounded by the valuation at a prime of
      one base only (the sum must be an integer), and each exponent below
      0 or below the threshold of the sieve is fixed, an equation with one
      unknown less;
    * ``P`` linear: residue classes of the exponents, families;
    * ``P`` quadratic: ``Y**2 = sum`` after completing the square; a sieve
      by congruences (:func:`_value_sieve`) leaves only parity classes in
      which one of two terms is a square, ``V**2``, and then ``(Y - V)(Y +
      V)`` is the other term, an S-unit equation (:func:`_factored_class`);
      ``2**x + 3**y = z**2``;
    * higher degrees: the sieve must exclude every class of large
      exponents.

    ``NotImplementedError`` when the sieve leaves other classes."""
    for t in terms:
        if any(t.bases[k] != 1 for k in exps) and t.degrees[iy]:
            raise NotImplementedError('a product of a power and a polynomial in another unknown')
    flipped: set[int] = set()
    for k in exps:
        sides = {t.bases[k] > 1 for t in terms if t.bases[k] != 1}
        if len(sides) != 1:
            raise NotImplementedError('an exponent of bases on both sides of 1')
        if sides == {False}:
            flipped.add(k)
    if flipped:
        turned = [_Term(t.coefficient, t.degrees, tuple(1/b if k in flipped else b for k, b in enumerate(t.bases)),
                        t.signs) for t in terms]
        turned_bounds = [(None if high is None else -high, None if low is None else -low) if k in flipped
                         else (low, high) for k, (low, high) in enumerate(bounds)]
        found = _polynomial_and_powers(turned, unknowns, turned_bounds, iy, exps)
        return {tuple(expand(mul(Integer(-1), v)) if k in flipped else v for k, v in enumerate(solution))
                for solution in found}
    if any(t.bases[k].denominator != 1 for t in terms for k in exps):
        raise NotImplementedError('a power of a rational number which is not an integer')
    scale = 1
    for t in terms:
        scale = scale*t.coefficient.denominator//gcd(scale, t.coefficient.denominator)
    result: set[Solution] = set()
    # the lower bounds of the exponents in the region still to be solved
    known: dict[int, int] = {}
    for k in exps:
        low = bounds[k][0]
        if low is not None:
            known[k] = low
    lows: dict[int, int] = {}
    while len(lows) < len(exps):
        progress = False
        for k in exps:
            if k in lows:
                continue
            bound = _negative_exponent_bound(terms, exps, k, scale, known)
            if bound is not None and (k not in known or bound > known[k]):
                known[k] = bound
            if k not in known:
                continue
            low, high = known[k], bounds[k][1]
            if high is not None:
                if high - low > _FINITE_RANGE:
                    raise NotImplementedError('a wide finite range of an exponent')
                for value in range(low, high + 1):
                    result |= _solve_fixed(terms, unknowns, bounds, k, value)
                return result
            for value in range(low, 0):
                result |= _solve_fixed(terms, unknowns, bounds, k, value)
            lows[k] = known[k] = max(low, 0)
            progress = True
        if progress:
            continue
        k = next(j for j in exps if j not in lows)
        cases = _tie_cases(terms, exps, k, scale)
        if cases is None:
            raise NotImplementedError('negative exponents which no valuation bounds')
        lower, ties = cases
        for tie in ties:
            result |= _solve_on_tie(terms, unknowns, bounds, tie)
        for j, bound in lower.items():
            if j not in lows and (j not in known or bound > known[j]):
                known[j] = bound
        if k not in known:
            raise NotImplementedError('negative exponents which no valuation bounds')
    # n_k = lows[k] + n'_k with n'_k >= 0: P(y) = sum c * prod b**n'
    polynomial: dict[int, int] = {}
    merged: dict[tuple[int, ...], int] = {}
    for t in terms:
        c = t.coefficient*scale
        if all(t.bases[k] == 1 for k in exps):
            polynomial[t.degrees[iy]] = polynomial.get(t.degrees[iy], 0) + int(c)
            continue
        bases = tuple(int(t.bases[k]) for k in exps)
        for b, k in zip(bases, exps):
            c *= b**lows[k]
        merged[bases] = merged.get(bases, 0) - int(c)
    power_terms = [(c, bases) for bases, c in merged.items() if c]
    degree = max((e for e, c in polynomial.items() if c), default=0)
    P = [polynomial.get(e, 0) for e in range(degree, -1, -1)]
    d = len(exps)
    if degree == 0 or not power_terms:
        raise ArithmeticError('no polynomial or no power after collecting the terms')
    names = ['t'] if d == 1 else ['t_%d' % j for j in range(d)]
    parameters = [_parameter(name, unknowns, True) for name in names]
    pairs: list[tuple[Expr, tuple[Expr, ...]]] = []
    if degree == 1:
        pairs = _linear_classes(P[0], P[1], power_terms, d, parameters)
    else:
        square = _completed_square(P, power_terms) if degree == 2 else None
        if square is not None and len(square[0]) == 1 and all(b != 1 for b in square[0][0][1]):
            pairs = _square_classes(power_terms, square, d, parameters)
        else:
            acceptable: set[tuple[int, ...]] = set()
            if square is not None:
                acceptable = {parity for parity in product((0, 1), repeat=d)
                              if _factorable(square[0], parity) is not None}
            classes: Optional[set[tuple[int, ...]]] = None
            threshold = 0
            for threshold in _VALUE_SIEVE_THRESHOLDS:
                classes = _value_sieve(P, power_terms, threshold, acceptable)
                if classes is not None:
                    break
            valuation_ties: list[_Tie] = []
            if classes is None and square is not None:
                # the valuation of Y**2 is even: classes left only with ties
                for p in sorted({q for _, bases in square[0] for b in bases if b != 1 for q in factorint(b)}):
                    split = _valuation_classes(square[0], d, p)
                    if split is None or not split[0]:
                        continue
                    excluded, p_ties = split
                    for threshold in _VALUE_SIEVE_THRESHOLDS:
                        classes = _value_sieve(P, power_terms, threshold, acceptable | excluded)
                        if classes is not None:
                            break
                    if classes is not None:
                        classes -= excluded
                        valuation_ties = p_ties
                        break
            if classes is None:
                raise NotImplementedError('no congruence leaves only factorable classes of the exponents')
            for k in exps:
                for value in range(threshold):
                    result |= _solve_fixed(terms, unknowns, bounds, k, lows[k] + value)
            for a, b, a0, alpha, b0, beta in valuation_ties:
                ka, kb = exps[a], exps[b]
                if a == b:
                    result |= _solve_fixed(terms, unknowns, bounds, ka, lows[ka] + a0)
                else:
                    result |= _solve_on_tie(terms, unknowns, bounds, (ka, kb, lows[ka] + a0, alpha, lows[kb] + b0, beta))
            if square is not None:
                for parity in sorted(classes):
                    pairs += _factored_class(P, power_terms, square, parity, parameters[0])
    for y_expr, n_exprs in pairs:
        values: list[Expr] = [Integer(0)]*len(unknowns)
        values[iy] = y_expr
        for k, e in zip(exps, n_exprs):
            values[k] = expand(add(Integer(lows[k]), e))
        result.add(tuple(values))
    return result


# ---------------------------------------------------------------------------
# a split quadratic form equal to a power

def _eventual_period(ell: int, modulus: int) -> tuple[int, int]:
    """The preperiod and the period of ``ell**i`` modulo ``modulus``."""
    modulus = abs(modulus)
    seen: dict[int, int] = {}
    i, value = 0, 1 % modulus
    while value not in seen:
        seen[value] = i
        i, value = i + 1, value*ell % modulus
    return seen[value], i - seen[value]


def _power_of(ell: int, start: int, step: int, parameter: Symbol) -> Expr:
    """``ell**(start + step*parameter)`` (``ell**start`` for ``step = 0``)."""
    if step == 0:
        return Integer(ell**start)
    return power(Integer(ell), add(Integer(start), mul(Integer(step), parameter)))


#: a class of exponents ``start + step*s`` (``s >= 0``; ``step = 0`` for
#: the single value ``start``)
_ExponentClass = tuple[int, int]


def _split_families(classes: tuple[_ExponentClass, _ExponentClass], least: int
                    ) -> list[tuple[_ExponentClass, _ExponentClass]]:
    """The classes of two exponents ``i, j`` restricted to ``i + j >=
    least``, as a union of classes of the same kind."""
    (i0, p), (j0, q) = classes
    if i0 + j0 >= least:
        return [classes]
    if p == 0 and q == 0:
        return []
    if q == 0:
        return [((i0 + p*_ceil_div(least - i0 - j0, p), p), (j0, 0))]
    if p == 0:
        return [((i0, 0), (j0 + q*_ceil_div(least - i0 - j0, q), q))]
    # p = q: s + t >= K, as s >= K, or s = s' < K and t >= K - s'
    K = _ceil_div(least - i0 - j0, p)
    pieces: list[tuple[_ExponentClass, _ExponentClass]] = [((i0 + p*K, p), (j0, q))]
    for s_value in range(K):
        pieces.append(((i0 + p*s_value, 0), (j0 + q*(K - s_value), q)))
    return pieces


def _form_and_power(terms: list[_Term], unknowns: list[Symbol], bounds: list[Bounds], pair: list[int],
                    ix: int) -> set[Solution]:
    """``Q(x1, x2) = r*B**n`` for a binary quadratic form ``Q`` with a
    square discriminant and ``B`` a power ``ell**e`` of a prime. ``Q =
    kappa*L1*L2`` over the integers: ``L1 = sigma*delta*ell**i``, ``L2 =
    sigma*(rho0/delta)*ell**j`` with ``r/kappa = rho0*ell**w``, ``delta`` a
    positive divisor of ``rho0``, ``i + j = w + e*n``; the inverse of
    ``(L1, L2)`` is integral in classes of ``i`` and ``j`` (``ell**i``
    modulo the determinant is eventually periodic). For ``Q = kappa*L**2``,
    ``L = Y`` is a line of solutions for every ``Y`` with ``kappa*Y**2 =
    r*B**n``."""
    i1, i2 = pair
    x1, x2 = unknowns[i1], unknowns[i2]
    form_terms: list[Expr] = []
    powers: dict[Fraction, Fraction] = {}
    for term in terms:
        degree = term.degrees[i1] + term.degrees[i2]
        if term.bases[ix] == 1:
            if degree != 2:
                raise NotImplementedError('a quadratic polynomial which is not a form, equal to a power')
            form_terms.append(mul(Rational(term.coefficient.numerator, term.coefficient.denominator),
                                  power(x1, Integer(term.degrees[i1])), power(x2, Integer(term.degrees[i2]))))
        elif degree:
            raise NotImplementedError('a product of a power and a polynomial in other unknowns')
        else:
            powers[term.bases[ix]] = powers.get(term.bases[ix], Fraction(0)) - term.coefficient
    powers = {b: c for b, c in powers.items() if c}
    if len(powers) != 1:
        raise NotImplementedError('a quadratic form equal to a sum of powers of different bases')
    (B, r), = powers.items()
    low, high = bounds[ix]
    flip = B < 1
    if flip:
        B, low, high = 1/B, (None if high is None else -high), (None if low is None else -low)
    form = [Fraction(0)]*3
    for term in terms:
        if term.bases[ix] == 1:
            form[term.degrees[i2]] += term.coefficient
    if form[1]*form[1] - 4*form[0]*form[2] < 0:
        return _definite_form_and_power((form[0], form[1], form[2]), r, B, (low, high), unknowns, (i1, i2, ix), flip)
    found = perfect_power(B.numerator) if B.denominator == 1 else None
    root, e = found if found is not None else (B.numerator, 1)
    if B.denominator != 1 or len(factorint(root)) != 1:
        raise NotImplementedError('a quadratic form equal to a power of a number which is not a prime power')
    ell = root
    content, factors = factor_list(add(*form_terms), x1, x2)
    if not isinstance(content, Rational):
        raise NotImplementedError('a form with irrational coefficients')
    linear: list[tuple[int, int]] = []
    for factor, multiplicity in factors:
        poly = Poly(factor, x1, x2)
        if poly.total_degree() != 1 or not isinstance(multiplicity, Integer):
            raise NotImplementedError('a quadratic form which does not split, equal to a power')
        a, b = poly.coeff_monomial((1, 0)), poly.coeff_monomial((0, 1))
        if not isinstance(a, Integer) or not isinstance(b, Integer):
            raise NotImplementedError('a form with rational factors')
        linear += [(a.p, b.p)]*multiplicity.p
    rho = r/Fraction(content.p, content.q)
    w = _valuation(rho.numerator, ell) - _valuation(rho.denominator, ell)
    rho0 = rho/Fraction(ell)**w
    s_param = _parameter('t_0', unknowns, True)
    t_param = _parameter('t_1', unknowns, True)
    solutions: set[Solution] = set()

    def emit(v1: Expr, v2: Expr, n: Expr) -> None:
        values: list[Expr] = [Integer(0)]*len(unknowns)
        values[i1], values[i2] = expand(v1), expand(v2)
        values[ix] = expand(mul(Integer(-1), n)) if flip else expand(n)
        solutions.add(tuple(values))

    if rho0.denominator != 1:
        return solutions
    if linear[0] == linear[1] or linear[0] == (-linear[1][0], -linear[1][1]):
        return _square_form_and_power(linear[0], content, r, B, (low, high), unknowns, (i1, i2, ix), flip)
    (a1, b1), (a2, b2) = linear
    det = a1*b2 - a2*b1
    n_min = _ceil_div(-w, e)
    pre, period = _eventual_period(ell, det)
    step = period*e//gcd(period, e)
    classes: list[_ExponentClass] = [(i, 0) for i in range(pre)] + [(i, step) for i in range(pre, pre + step)]
    if high is not None:
        n_values = range(max(n_min, low if low is not None else n_min), high + 1)
    else:
        n_values = range(0)
    least = w + e*low if low is not None and high is None else 0
    for delta in divisors(abs(rho0.numerator)):
        for sigma in (1, -1):
            A1, A2 = sigma*delta, sigma*rho0.numerator//delta
            if high is not None:
                for n in n_values:
                    N = w + e*n
                    for i in range(N + 1):
                        L1, L2 = A1*ell**i, A2*ell**(N - i)
                        if (b2*L1 - b1*L2) % det == 0 and (a1*L2 - a2*L1) % det == 0:
                            emit(Integer((b2*L1 - b1*L2)//det), Integer((a1*L2 - a2*L1)//det), Integer(n))
                continue
            for ci in classes:
                for cj in classes:
                    i0, j0 = ci[0], cj[0]
                    if (i0 + j0 - w) % e:
                        continue
                    L1, L2 = A1*ell**i0, A2*ell**j0
                    if (b2*L1 - b1*L2) % det or (a1*L2 - a2*L1) % det:
                        continue
                    for (i0, p), (j0, q) in _split_families((ci, cj), max(least, 0)):
                        power_i = _power_of(ell, i0, p, s_param)
                        power_j = _power_of(ell, j0, q, t_param)
                        v1 = mul(Rational(1, det), add(mul(Integer(b2*A1), power_i), mul(Integer(-b1*A2), power_j)))
                        v2 = mul(Rational(1, det), add(mul(Integer(a1*A2), power_j), mul(Integer(-a2*A1), power_i)))
                        n_expr = add(Integer((i0 + j0 - w)//e), mul(Integer(p//e), s_param),
                                     mul(Integer(q//e), t_param))
                        emit(v1, v2, n_expr)
    return solutions


#: the largest prime of the base at which the descent is checked, and the
#: largest square of the second unknown searched for the representations
_DESCENT_PRIME: Final = 2000
_REPRESENTATION_SEARCH: Final = 10**7


def _descends(a: int, b: int, c: int, p: int) -> bool:
    """Whether ``p**2`` dividing ``Q = a*x**2 + b*x*y + c*y**2`` (a
    primitive form) forces ``p`` to divide ``x`` and ``y``: no zero
    ``(x, y) != (0, 0)`` modulo ``p`` lifts to a zero modulo ``p**2``. Up to
    a unit the zeros are ``(1, y)`` and ``(0, 1)``; by Taylor ``Q(v + p w) =
    Q(v) + p grad Q(v).w (mod p**2)``, so a zero lifts exactly when its
    gradient is nonzero modulo ``p`` or ``Q(v) = 0 (mod p**2)``. True for
    the primes which are inert, false for those which split; the ramified
    ones depend on the form (``x**2 + y**2`` at 2: yes)."""
    modulus = p*p
    for x, y in [(0, 1)] + [(1, y) for y in range(p)]:
        value = a*x*x + b*x*y + c*y*y
        if value % p:
            continue
        if value % modulus == 0 or (2*a*x + b*y) % p or (b*x + 2*c*y) % p:
            return False
    return True


def _representations(a: int, b: int, c: int, N: int) -> list[tuple[int, int]]:
    """The integer ``(x, y)`` with ``a*x**2 + b*x*y + c*y**2 = N`` for a
    positive definite form: ``4 a Q = (2 a x + b y)**2 + D y**2``, ``D =
    4 a c - b**2``, bounds ``y``."""
    if N < 0:
        return []
    D = 4*a*c - b*b
    top = 4*a*N//D
    if top > _REPRESENTATION_SEARCH:
        raise NotImplementedError('too many values to search for the representations by a form')
    found: list[tuple[int, int]] = []
    for y in range(-isqrt(top), isqrt(top) + 1):
        disc = 4*a*N - D*y*y
        if disc < 0:
            continue
        root = isqrt(disc)
        if root*root != disc:
            continue
        for sign in ((1, -1) if root else (1,)):
            numerator = -b*y + sign*root
            if numerator % (2*a) == 0:
                found.append((numerator//(2*a), y))
    return found


#: the discriminants of the imaginary quadratic fields of class number one
#: (Heegner, Baker, Stark): their rings of integers have unique factorisation
_CLASS_NUMBER_ONE: Final = (-3, -4, -7, -8, -11, -19, -43, -67, -163)

#: an element ``x + y*omega`` of ``Z[omega]``
_QuadraticInteger = tuple[int, int]


class _QuadraticOrder:
    """The ring ``Z[omega]``, ``omega**2 = b*omega - c``, whose norm ``N(x
    + y*omega) = x**2 + b*x*y + c*y**2`` is the principal form of
    discriminant ``b**2 - 4*c``; ``sign = -1`` when the given form is
    ``x**2 - x*y + c*y**2`` (``y`` of the form is ``-y`` here)."""

    def __init__(self, b: int, c: int, sign: int) -> None:
        self.b: Final[int] = b
        self.c: Final[int] = c
        self.sign: Final[int] = sign

    def product(self, u: _QuadraticInteger, v: _QuadraticInteger) -> _QuadraticInteger:
        (x1, y1), (x2, y2) = u, v
        return x1*x2 - self.c*y1*y2, x1*y2 + x2*y1 + self.b*y1*y2

    def power(self, u: _QuadraticInteger, k: int) -> _QuadraticInteger:
        result = (1, 0)
        for _ in range(k):
            result = self.product(result, u)
        return result

    def conjugate(self, u: _QuadraticInteger) -> _QuadraticInteger:
        x, y = u
        return x + self.b*y, -y

    def elements(self, N: int) -> list[_QuadraticInteger]:
        """The elements of norm ``N``, units included."""
        return _representations(1, self.b, self.c, N)

    def omega(self) -> Expr:
        if self.b == 0:
            return mul(I, sqrt(Integer(self.c)))
        return mul(Rational(1, 2), add(Integer(1), mul(I, sqrt(Integer(4*self.c - 1)))))

    def expr(self, u: _QuadraticInteger) -> Expr:
        return add(Integer(u[0]), mul(Integer(u[1]), self.omega()))


def _class_number_one_order(a: int, b: int, c: int) -> Optional[_QuadraticOrder]:
    """The ring of integers of which the primitive positive definite form
    ``a*x**2 + b*x*y + c*y**2`` is the norm form, when it is ``x**2 +
    x*y + c*y**2`` or ``x**2 + c*y**2`` (or ``x**2 - x*y + c*y**2``) and
    the field has class number one; ``None`` otherwise."""
    if a != 1 or b not in (-1, 0, 1) or b*b - 4*c not in _CLASS_NUMBER_ONE:
        return None
    return _QuadraticOrder(abs(b), c, -1 if b < 0 else 1)


def _split_shape(field: _QuadraticOrder, base: int) -> Optional[int]:
    """The prime ``p`` of ``base`` which splits in ``field`` when it is the
    only one, to the first power, and the inert primes of ``base`` have even
    exponents; ``None`` otherwise."""
    discriminant = field.b*field.b - 4*field.c
    split: list[int] = []
    for q, e in factorint(base).items():
        if discriminant % q == 0:
            continue
        if field.elements(q):
            if e != 1:
                return None
            split.append(q)
        elif e % 2:
            return None
    return split[0] if len(split) == 1 else None


def _factorisation_families(field: _QuadraticOrder, r0: int, base: int, unknowns: Sequence[Symbol]
                    ) -> list[tuple[Expr, Expr, Expr]]:
    """The families ``(x, y, n)`` of ``Q(x, y) = r0*base**n``, ``n >= 0``,
    ``Q`` the norm form of ``field`` (unique factorisation) and ``base``
    of the shape of :func:`_split_shape` with the split prime ``p =
    pi*conj(pi)``. ``alpha = x + y*omega`` has the norm ``r0*base**n``;
    its exponents at a ramified prime ``theta`` and at an inert ``q`` are
    fixed by ``n``, at ``pi`` and ``conj(pi)`` they are ``a + b = n +
    v_p(r0)``, and the rest is an element ``g`` of norm ``r``, the part of
    ``r0`` prime to ``base`` (finitely many). With ``mu`` the product of
    ``theta**v_theta(base)`` and ``q**(v_q(base)/2)``, ``Gamma`` that of
    ``theta**v_theta(r0)`` and ``q**(v_q(r0)/2)``, and ``rho = v_p(r0)``:
    ``alpha = g*Gamma*pi**rho*(pi*mu)**t_0*(conj(pi)*mu)**t_1`` (``n =
    t_0 + t_1``), and for ``a = j < rho`` ``alpha =
    g*Gamma*pi**j*conj(pi)**(rho - j)*(conj(pi)*mu)**t_1`` (``n =
    t_1``). Then ``y = (alpha - conj(alpha))/(omega - conj(omega))`` and
    ``x = alpha - y*omega``."""
    p = _split_shape(field, base)
    if p is None or r0 <= 0:
        return []
    discriminant = field.b*field.b - 4*field.c
    pi = field.elements(p)[0]
    pi_bar = field.conjugate(pi)
    rho = _valuation(r0, p)
    rest = r0//p**rho
    mu: _QuadraticInteger = (1, 0)
    gamma: _QuadraticInteger = (1, 0)
    for q, e in factorint(base).items():
        if q == p:
            continue
        v = _valuation(r0, q)
        rest //= q**v
        if discriminant % q == 0:
            theta = field.elements(q)[0]
            mu, gamma = field.product(mu, field.power(theta, e)), field.product(gamma, field.power(theta, v))
        else:
            if v % 2:
                return []
            mu, gamma = field.product(mu, (q**(e//2), 0)), field.product(gamma, (q**(v//2), 0))
    s = _parameter('t_0', unknowns, True)
    t = _parameter('t_1', unknowns, True)
    first, second = field.product(pi, mu), field.product(pi_bar, mu)
    shapes: list[tuple[_QuadraticInteger, list[tuple[_QuadraticInteger, Symbol]], Expr]] = []
    for g in field.elements(rest):
        start = field.product(g, gamma)
        shapes.append((field.product(start, field.power(pi, rho)), [(first, s), (second, t)], add(s, t)))
        for j in range(rho):
            constant = field.product(start, field.product(field.power(pi, j), field.power(pi_bar, rho - j)))
            shapes.append((constant, [(second, t)], t))
    omega = field.omega()
    omega_bar = field.expr(field.conjugate((0, 1)))
    root = power(add(omega, mul(Integer(-1), omega_bar)), Integer(-1))
    result: list[tuple[Expr, Expr, Expr]] = []
    for constant, factors, n in shapes:
        alpha = mul(field.expr(constant), *[power(field.expr(f), parameter) for f, parameter in factors])
        alpha_bar = mul(field.expr(field.conjugate(constant)),
                        *[power(field.expr(field.conjugate(f)), parameter) for f, parameter in factors])
        y = expand(mul(root, add(alpha, mul(Integer(-1), alpha_bar))))
        x = expand(mul(root, add(mul(alpha_bar, omega), mul(Integer(-1), alpha, omega_bar))))
        result.append((x, expand(mul(Integer(field.sign), y)), n))
    return result


def _definite_form_and_power(form: tuple[Fraction, Fraction, Fraction], r: Fraction, B: Fraction, bounds: Bounds,
                             unknowns: list[Symbol], indices: tuple[int, int, int], flip: bool) -> set[Solution]:
    """``Q(x1, x2) = r*B**n`` for a positive or negative definite binary
    quadratic form ``Q`` and an integer ``B >= 2`` (``x**2 + y**2 =
    2**n``). When ``p**2 | Q(x1, x2)`` forces ``p | x1, x2`` at every
    prime ``p`` of ``B`` (:func:`_descends`: the primes of ``B`` are inert
    or suitably ramified for ``Q``), every solution with ``n >= 2`` is
    ``B`` times one with ``n - 2``: the solutions are the families
    ``B**t*(x0, y0)``, ``n = n0 + 2 t``, over the finitely many
    representations ``Q(x0, y0) = r B**n0`` with ``n0`` the two least
    exponents, and the points of the negative ``n`` for which ``r B**n``
    is an integer. When a prime splits (``x**2 + y**2 = 5**n`` has more
    and more solutions) and ``Q`` is the norm form of the ring of integers
    of an imaginary quadratic field of class number one (``x**2 + y**2``,
    ``x**2 + 2*y**2``, ``x**2 + x*y + y**2``, ...), unique factorisation
    gives the families ``x + y*omega = g*(pi*mu)**t_0*(conj(pi)*mu)**t_1``
    (:func:`_factorisation_families`) for one split prime to the first power;
    ``NotImplementedError`` for the other split cases."""
    i1, i2, ix = indices
    low, high = bounds
    if B.denominator != 1:
        raise NotImplementedError('a definite form equal to a power of a rational number')
    base = B.numerator
    scale = 1
    for value in form:
        scale = scale*value.denominator//gcd(scale, value.denominator)
    # the form a*x1**2 + b*x1*x2 + c*x2**2, primitive with a > 0
    a, b, c = (int(value*scale) for value in form)
    content = gcd(gcd(a, b), c)
    if a < 0:
        content = -content
    a, b, c = a//content, b//content, c//content
    rho = r*scale/content
    primes = list(factorint(base))
    field: Optional[_QuadraticOrder] = None
    if any(p > _DESCENT_PRIME for p in primes) or not all(_descends(a, b, c, p) for p in primes):
        field = _class_number_one_order(a, b, c)
        if field is None or _split_shape(field, base) is None:
            raise NotImplementedError('a definite form equal to a power of a prime which splits')
    if any(base % p for p in factorint(rho.denominator)):
        return set()
    solutions: set[Solution] = set()

    def emit(v1: Expr, v2: Expr, n: Expr) -> None:
        values: list[Expr] = [Integer(0)]*len(unknowns)
        values[i1], values[i2] = expand(v1), expand(v2)
        values[ix] = expand(mul(Integer(-1), n)) if flip else expand(n)
        solutions.add(tuple(values))

    def points(n: int) -> None:
        N = rho*Fraction(base)**n
        if N.denominator != 1:
            return
        for x0, y0 in _representations(a, b, c, N.numerator):
            emit(Integer(x0), Integer(y0), Integer(n))

    # the least n at which rho*B**n is an integer
    start = 0
    while (rho*Fraction(base)**start).denominator != 1:
        start += 1
    n = start - 1
    while (rho*Fraction(base)**n).denominator == 1:
        if _in_bounds(n, (low, high)):
            points(n)
        n -= 1
    if high is not None:
        if high - max(start, low if low is not None else start) > _FINITE_RANGE:
            raise NotImplementedError('a wide finite range of an exponent')
        for n in range(max(start, low if low is not None else start), high + 1):
            points(n)
        return solutions
    if field is not None:
        first = max(start, low if low is not None else start)
        r0 = rho*Fraction(base)**first
        for v1, v2, n_expr in _factorisation_families(field, r0.numerator, base, unknowns):
            emit(v1, v2, add(Integer(first), n_expr))
        return solutions
    t = _parameter('t', unknowns, True)
    for n0 in (start, start + 1):
        N = rho*Fraction(base)**n0
        shift = 0 if low is None or n0 >= low else _ceil_div(low - n0, 2)
        for x0, y0 in _representations(a, b, c, N.numerator):
            m = add(t, Integer(shift))
            scale_expr = power(Integer(base), m)
            emit(mul(Integer(x0), scale_expr), mul(Integer(y0), scale_expr), add(Integer(n0), mul(Integer(2), m)))
    return solutions


def _square_form_and_power(line: tuple[int, int], content: Rational, r: Fraction, B: Fraction, bounds: Bounds,
                           unknowns: list[Symbol], indices: tuple[int, int, int], flip: bool) -> set[Solution]:
    """``kappa*(a*x1 + b*x2)**2 = r*B**n``: ``a*x1 + b*x2 = Y`` for the
    ``Y`` of :func:`_power_families`, the line ``Y*(u0, v0) + s*(b, -a)``
    (``a*u0 + b*v0 = 1``) with ``s`` any integer."""
    i1, i2, ix = indices
    a, b = line
    g = gcd(a, b)
    a, b = a//g, b//g
    kappa = Fraction(content.p, content.q)*g*g
    # kappa*Y**2 = r*B**n with integers: scale both sides
    scale = kappa.denominator*r.denominator
    alpha, R = int(kappa*scale), int(r*scale)
    u0, v0 = _bezout(a, b)
    t = _parameter('t_0', unknowns, True)
    s = _parameter('t_1', unknowns, False)
    solutions: set[Solution] = set()
    low, high = bounds
    progressions: list[_Progression] = []
    n = -1
    while (Fraction(R)/Fraction(int(B))**(-n)).denominator == 1:
        for root in _signed_square_roots(Fraction(R)*B**n/alpha):
            progressions.append((n, 0, Integer(root)))
        n -= 1
    progressions += _power_families(alpha, 2, R, int(B), 1, 0, t)
    for start, step, Y in progressions:
        found: list[tuple[Expr, Expr]] = []
        if step == 0:
            if _in_bounds(start, (low, high)):
                found.append((Integer(start), Y))
        else:
            first = 0 if low is None or start >= low else _ceil_div(low - start, step)
            if high is not None:
                for k in range(first, (high - start)//step + 1):
                    found.append((Integer(start + step*k), expand(Y.subs(t, Integer(k)))))
            else:
                found.append((add(Integer(start + step*first), mul(Integer(step), t)),
                              expand(Y.subs(t, add(t, Integer(first))))))
        for n_expr, Y_expr in found:
            values: list[Expr] = [Integer(0)]*len(unknowns)
            values[i1] = expand(add(mul(Integer(u0), Y_expr), mul(Integer(b), s)))
            values[i2] = expand(add(mul(Integer(v0), Y_expr), mul(Integer(-a), s)))
            values[ix] = expand(mul(Integer(-1), n_expr)) if flip else n_expr
            solutions.add(tuple(values))
    return solutions


def _signed_square_roots(value: Fraction) -> list[int]:
    if value.denominator != 1 or value < 0:
        return []
    w = _kth_root(value.numerator, 2)
    if w is None:
        return []
    return [w, -w] if w else [0]


def _bezout(a: int, b: int) -> tuple[int, int]:
    """``(u, v)`` with ``a*u + b*v = 1`` for coprime ``a, b``."""
    old_r, r = a, b
    old_u, u = 1, 0
    old_v, v = 0, 1
    while r:
        q = old_r//r
        old_r, r = r, old_r - q*r
        old_u, u = u, old_u - q*u
        old_v, v = v, old_v - q*v
    if old_r < 0:
        return -old_u, -old_v
    return old_u, old_v
