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
  equal valuations at the primes shared by every term, and otherwise
  congruences which bound one exponent (Bertók and Hajdu);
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
  congruences do not bound the exponents, never an incomplete answer.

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
>>> sorted(diophantine(x**2 + 2**y - z**2), key=str)    # z**2 - x**2 = 2**y
[(-2**t_0 + 2**t_1, t_0 + t_1 + 2, 2**t_0 + 2**t_1), (0, 0, -1), (0, 0, 1), (2**t_0 - 2**t_1, t_0 + t_1 + 2, -2**t_0 - 2**t_1)]

In the last one ``t_0`` and ``t_1`` range over the nonnegative integers.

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
from math import comb, gcd
from typing import Final, Optional, Sequence

from sympy_extras.core.add import Add, add
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import Mul, mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow as power
from sympy_extras.core.basic import preorder_traversal
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.ntheory import divisors, factorint, perfect_power
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.solvers.diophantine import _contradicts, diophantine
from sympy_extras.solvers.exponential_diophantine import (Bounds, ExponentialTerm, RationalPowerTerm,
                                                          _evaluate, _exponent_of, _integer_roots, _valuation,
                                                          exponential_polynomial_roots, power_sum_solutions,
                                                          ramanujan_nagell)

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
    return _kept(_solve(terms, list(unknowns), bounds), unknowns)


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
        raise NotImplementedError('a polynomial equal to a sum of powers of different bases')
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
