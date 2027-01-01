"""Equations with radicals of the unknown: a tower of radicals, its
elimination, and the values of the radicals at a root.

An equation ``f = 0`` in which the unknown ``x`` occurs in rational powers
of rational functions of ``x``, of the parameters and of other such powers
(radicals of several bases, nested radicals: ``sqrt(x) + sqrt(x + a) = 1``,
``sqrt(x + sqrt(x)) = 2``) is written with one variable per radical
(:func:`radical_tower`): ``t_i**q_i = b_i = n_i/d_i``, with ``n_i``, ``d_i``
polynomials in ``x``, the parameters and the inner variables ``t_0, ...,
t_(i-1)``, and ``f = F(x, t)/D(x, t)`` with ``F`` and ``D`` polynomials.

The radicals are eliminated from the outermost inwards
(:func:`eliminate`). At each step the polynomial ``F_i``, reduced by
``t_i**q_i = n_i/d_i`` (times a power of ``d_i``) to a degree ``m < q_i``
in ``t_i``, and ``T_i = d_i*t_i**q_i - n_i`` give their resultant
``F_(i-1)``, free of ``t_i``, and their first subresultant ``S_1 =
s_1*t_i + s_0``, which lies in the ideal of ``F_i`` and ``T_i`` ([1],
[2]): where the resultant vanishes and neither ``d_i`` nor ``s_1`` does,
``F_i`` and ``T_i`` have exactly one common root, ``t_i = -s_0/s_1``. The
last resultant ``R(x)`` vanishes at every solution. At a root ``v`` of
``R`` where no ``d_i``, no ``s_1`` and not ``D`` vanish, the system ``F =
0, t_i**q_i = b_i`` has exactly one solution ``(t_0, ..., t_(K-1))``,
found inwards out (:func:`radical_values`), and ``v`` solves ``f = 0``
exactly when each ``t_i`` is the principal root: ``t_i = 0`` or ``-pi/q_i
< arg(t_i) <= pi/q_i``. This is an exact condition on the parameters,
with no value of them tried: :func:`~sympy_extras.solvers.solvers.solve_equation`
makes it the condition of the root.

A step whose reduced polynomial is free of ``t_i`` leaves ``t_i`` any of
its values: the principal one does, and ``t_i`` is the principal root at
the back substitution.

The module imports no SymPy; the algorithm is original (the classical
isolation of the radicals and raising to powers, as resultants, with the
values of the radicals kept).

References
==========

.. [1] J. von zur Gathen, J. Gerhard, Modern Computer Algebra, third
   edition, Cambridge University Press, 2013, chapter 6 (resultants and
   subresultants, the gcd from the subresultants).
.. [2] S. Basu, R. Pollack, M.-F. Roy, Algorithms in Real Algebraic
   Geometry, second edition, Springer, 2006, chapter 4 (subresultants and
   their specialisation).
"""
from __future__ import annotations

import math
from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add, add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import Pow, pow
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.settings import settings

__all__ = ['RadicalTower', 'Elimination', 'radical_tower', 'eliminate', 'radical_values']

#: the most radicals of a tower, and the largest product of their indices
MAX_RADICALS = 4
MAX_BRANCHES = 24

#: the largest size of the determinants of the subresultants (a reduced
#: polynomial of degree ``m`` and an index ``q`` give ``m + q - 2``)
_MAX_SIZE = 6

_ZERO = Integer(0)
_ONE = Integer(1)


class RadicalTower:
    """``f = F(x, t)/D(x, t)`` with ``t_i**q_i = n_i/d_i``, the ``n_i``
    and ``d_i`` polynomials in ``x``, the parameters and ``t_0, ...,
    t_(i-1)``: :attr:`variables` ``t_i``, :attr:`indices` ``q_i``,
    :attr:`numerators` ``n_i``, :attr:`denominators` ``d_i``,
    :attr:`polynomial` ``F``, :attr:`denominator` ``D``."""

    def __init__(self, x: Symbol, variables: Sequence[Dummy], indices: Sequence[int],
                 numerators: Sequence[Expr], denominators: Sequence[Expr], polynomial: Expr,
                 denominator: Expr) -> None:
        self.x: Final[Symbol] = x
        self.variables: Final[tuple[Dummy, ...]] = tuple(variables)
        self.indices: Final[tuple[int, ...]] = tuple(indices)
        self.numerators: Final[tuple[Expr, ...]] = tuple(numerators)
        self.denominators: Final[tuple[Expr, ...]] = tuple(denominators)
        self.polynomial: Final[Expr] = polynomial
        self.denominator: Final[Expr] = denominator


#: the subresultant ``s_1*t + s_0`` of a step, ``None`` for a step which
#: leaves the radical free (its principal value)
Step = Optional[tuple[Expr, Expr]]


class Elimination:
    """The eliminant ``R(x)`` (:attr:`eliminant`) of a tower and, for each
    radical, the subresultant which gives its value (:attr:`steps`)."""

    def __init__(self, tower: RadicalTower, eliminant: Expr, steps: Sequence[Step]) -> None:
        self.tower: Final[RadicalTower] = tower
        self.eliminant: Final[Expr] = eliminant
        self.steps: Final[tuple[Step, ...]] = tuple(steps)


def _is_radical(node: Basic, watched: set[Basic]) -> bool:
    """Whether ``node`` is a power with an exponent which is a fraction
    (not an integer) of a base in which a watched symbol occurs."""
    return isinstance(node, Pow) and isinstance(node.exp, Rational) and not isinstance(node.exp, Integer) \
        and isinstance(node.base, Expr) and bool(node.base.free_symbols & watched)


def _innermost_radicals(e: Expr, watched: set[Basic]) -> list[Pow]:
    """The radicals of ``e`` (:func:`_is_radical`) with no radical in their
    base, in the order of a preorder traversal."""
    found: list[Pow] = []
    for node in preorder_traversal(e):
        if isinstance(node, Pow) and _is_radical(node, watched) and node not in found \
                and not any(_is_radical(inner, watched) for inner in node.base.atoms(Pow)):
            found.append(node)
    return found


def _fraction(e: Expr) -> tuple[Expr, Expr]:
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.radsimp import fraction
    numerator, denominator = fraction(together(e))
    return expand(numerator), expand(denominator)


def radical_tower(f: Expr, x: Symbol) -> Optional[RadicalTower]:
    """The tower of the radicals of ``f`` in ``x`` (:class:`RadicalTower`),
    innermost first; ``None`` when ``x`` occurs otherwise than in
    polynomials and radicals, when there is no radical, when one base is
    under two radicals of different depths, or beyond
    :data:`MAX_RADICALS` radicals and :data:`MAX_BRANCHES` branches.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.solvers.radical_equations import radical_tower
    >>> x, a = symbols('x a')
    >>> tower = radical_tower(sqrt(x + sqrt(x)) - a, x)
    >>> t0, t1 = tower.variables
    >>> tower.indices, tower.numerators == (x, x + t0), tower.polynomial == t1 - a
    ((2, 2), True, True)
    """
    variables: list[Dummy] = []
    indices: list[int] = []
    bases: list[Expr] = []
    watched: set[Basic] = {x}
    current = f
    while True:
        nodes = _innermost_radicals(current, watched)
        if not nodes:
            break
        level: list[Expr] = []
        level_indices: list[int] = []
        for node in nodes:
            assert isinstance(node.exp, Rational)
            base = as_expr(node.base)
            if base in bases:
                return None
            if base in level:
                i = level.index(base)
                level_indices[i] = math.lcm(level_indices[i], int(node.exp.q))
            else:
                level.append(base)
                level_indices.append(int(node.exp.q))
        rule: dict[Basic, Basic] = {}
        first = len(variables)
        for base, q in zip(level, level_indices):
            t = Dummy('t%d' % len(variables))
            variables.append(t)
            indices.append(q)
            bases.append(base)
            watched.add(t)
        if len(variables) > MAX_RADICALS or math.prod(indices) > MAX_BRANCHES:
            return None
        for node in nodes:
            assert isinstance(node.exp, Rational)
            i = first + level.index(as_expr(node.base))
            k = node.exp*indices[i]
            if not isinstance(k, Integer):
                return None
            rule[node] = pow(variables[i], k)
        current = as_expr(current.xreplace(rule))
    if not variables:
        return None
    generators: list[Expr] = [x, *variables]
    try:
        polynomial, denominator = _fraction(current)
        parts = [_fraction(b) for b in bases]
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    for e in [polynomial, denominator] + [p for pair in parts for p in pair]:
        if e.is_polynomial(*generators) is not True:
            return None
    if not polynomial.has(*variables):
        return None
    return RadicalTower(x, variables, indices, [n for n, _ in parts], [d for _, d in parts], polynomial,
                        denominator)


def _coefficients(e: Expr, t: Dummy) -> Optional[dict[int, Expr]]:
    """The coefficients of a polynomial in ``t`` by degree (the zero ones
    left out), ``None`` when ``e`` is not one."""
    gathered: dict[int, list[Expr]] = {}
    ex = expand(e)
    for term in (ex.args if isinstance(ex, Add) else (ex,)):
        c, k = as_expr(term).as_coeff_exponent(t)
        if c.has(t) or not isinstance(k, Integer) or k.p < 0:
            return None
        gathered.setdefault(int(k.p), []).append(c)
    result: dict[int, Expr] = {}
    for degree, cs in gathered.items():
        coefficient = expand(add(*cs))
        if coefficient != _ZERO:
            result[degree] = coefficient
    return result


def _reduced(polynomial: Expr, t: Dummy, q: int, n: Expr, d: Expr) -> Optional[dict[int, Expr]]:
    """The coefficients of ``d**k*F`` reduced by ``t**q = n/d`` to a
    degree below ``q`` in ``t`` (``k`` the least power which keeps it a
    polynomial)."""
    coefficients = _coefficients(polynomial, t)
    if coefficients is None:
        return None
    top = max((j//q for j in coefficients), default=0)
    gathered: dict[int, list[Expr]] = {}
    for j, c in coefficients.items():
        term = mul(c, pow(n, Integer(j//q)), pow(d, Integer(top - j//q)))
        gathered.setdefault(j % q, []).append(term)
    result: dict[int, Expr] = {}
    for degree, terms in gathered.items():
        coefficient = expand(add(*terms))
        if coefficient != _ZERO:
            result[degree] = coefficient
    return result


def _determinant(rows: list[list[Expr]]) -> Expr:
    """The determinant of a small square matrix, by cofactors."""
    size = len(rows)
    if size == 1:
        return rows[0][0]
    total: list[Expr] = []
    for j in range(size):
        entry = rows[0][j]
        if entry == _ZERO:
            continue
        minor = [row[:j] + row[j + 1:] for row in rows[1:]]
        sign = _ONE if j % 2 == 0 else Integer(-1)
        total.append(mul(sign, entry, _determinant(minor)))
    return expand(add(*total))


def _first_subresultant(f: dict[int, Expr], g: dict[int, Expr], m: int, n: int) -> Optional[tuple[Expr, Expr]]:
    """The coefficients ``(s_1, s_0)`` of the first subresultant of ``f``
    of degree ``m`` and ``g`` of degree ``n`` (``2 <= m < n``), by its
    determinantal formula: the rows of ``t**(n - 2)*f, ..., f,
    t**(m - 2)*g, ..., g`` on the columns of ``t**(m + n - 2), ..., t**2``
    and of ``t**k``, for ``k = 1, 0``."""
    size = m + n - 2
    if size > _MAX_SIZE:
        return None
    top = m + n - 2

    def row(p: dict[int, Expr], shift: int, columns: list[int]) -> list[Expr]:
        return [p.get(c - shift, _ZERO) if c - shift >= 0 else _ZERO for c in columns]

    result: list[Expr] = []
    for k in (1, 0):
        columns = list(range(top, 1, -1)) + [k]
        rows = [row(f, shift, columns) for shift in range(n - 2, -1, -1)] + \
               [row(g, shift, columns) for shift in range(m - 2, -1, -1)]
        result.append(_determinant(rows))
    return result[0], result[1]


def eliminate(tower: RadicalTower) -> Optional[Elimination]:
    """The elimination of the radicals of a tower from the outermost
    inwards (see the module): ``None`` when a step leaves nothing (the
    polynomial is zero modulo the definition of a radical, so that every
    branch solves it), when a resultant or a subresultant is not computed
    (coefficients of no domain of the native resultant, determinants
    beyond :data:`_MAX_SIZE`), and when the eliminant is zero.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.solvers.radical_equations import eliminate, radical_tower
    >>> x, a = symbols('x a')
    >>> elimination = eliminate(radical_tower(sqrt(x) + sqrt(x + a) - 1, x))
    >>> elimination.eliminant
    a**2 - 2*a - 4*x + 1
    """
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from sympy_extras.polys.polytools import resultant
    current = tower.polynomial
    steps: list[Step] = [None]*len(tower.variables)
    for k in reversed(range(len(tower.variables))):
        t, q = tower.variables[k], tower.indices[k]
        n, d = tower.numerators[k], tower.denominators[k]
        reduced = _reduced(current, t, q, n, d)
        if not reduced:
            return None
        m = max(reduced)
        if m == 0:
            current = reduced[0]
            continue
        if m == 1:
            c1, c0 = reduced[1], reduced.get(0, _ZERO)
            steps[k] = (c1, c0)
            current = expand(add(mul(d, pow(mul(Integer(-1), c0), Integer(q))),
                                 mul(Integer(-1), n, pow(c1, Integer(q)))))
        else:
            sub = _first_subresultant(reduced, {q: d, 0: mul(Integer(-1), n)}, m, q)
            if sub is None:
                return None
            steps[k] = sub
            polynomial = add(*[mul(c, pow(t, Integer(j))) for j, c in reduced.items()])
            defining = add(mul(d, pow(t, Integer(q))), mul(Integer(-1), n))
            try:
                found = attempt(lambda: resultant(polynomial, defining, t), settings.timeout, native=True)
            except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
                return None
            if found is None:
                return None
            current = expand(found)
        if current == _ZERO:
            return None
    return Elimination(tower, current, steps)


class RadicalValues:
    """The values of the radicals of a tower at a root ``v`` of its
    eliminant (:attr:`values`), the values of their bases
    (:attr:`bases`), whether each is the principal root of a step which
    leaves it free (:attr:`principal`), and the expressions which must not
    vanish for the values to be the only solution of the system at ``v``
    (:attr:`subresultants`, the ``s_1`` of the steps) and for ``v`` to be
    no pole (:attr:`poles`, the ``d_i`` and ``D``)."""

    def __init__(self, values: Sequence[Expr], bases: Sequence[Expr], principal: Sequence[bool],
                 subresultants: Sequence[Expr], poles: Sequence[Expr]) -> None:
        self.values: Final[tuple[Expr, ...]] = tuple(values)
        self.bases: Final[tuple[Expr, ...]] = tuple(bases)
        self.principal: Final[tuple[bool, ...]] = tuple(principal)
        self.subresultants: Final[tuple[Expr, ...]] = tuple(subresultants)
        self.poles: Final[tuple[Expr, ...]] = tuple(poles)


def _tidied(e: Expr) -> Expr:
    from sympy_extras.polys.polytools import cancel
    try:
        found = attempt(lambda: cancel(e), settings.timeout, native=True)
    except (TypeError, ValueError, ZeroDivisionError):
        return e
    return e if found is None else found


def radical_values(elimination: Elimination, v: Expr) -> Optional[RadicalValues]:
    """The values of the radicals at a root ``v`` of the eliminant, inwards
    out: ``-s_0/s_1`` of each step at ``v`` and the values found before, the
    principal root for a step which leaves the radical free
    (:attr:`RadicalValues.principal`); ``None`` when a substitution fails.

    >>> from sympy_extras.core import symbols, sqrt
    >>> from sympy_extras.solvers.radical_equations import eliminate, radical_tower, radical_values
    >>> x, a = symbols('x a')
    >>> elimination = eliminate(radical_tower(sqrt(x) + sqrt(x + a) - 1, x))
    >>> radical_values(elimination, (a - 1)**2/4).values
    (1/2 - a/2, a/2 + 1/2)
    """
    tower = elimination.tower
    rule: dict[Basic, Basic] = {tower.x: v}
    values: list[Expr] = []
    bases: list[Expr] = []
    principal: list[bool] = []
    subresultants: list[Expr] = []
    poles: list[Expr] = []
    try:
        for k, step in enumerate(elimination.steps):
            n = as_expr(tower.numerators[k]._xreplace_evaluated(rule))
            d = as_expr(tower.denominators[k]._xreplace_evaluated(rule))
            poles.append(d)
            base = _tidied(mul(n, pow(d, Integer(-1))))
            bases.append(base)
            if step is None:
                value = pow(base, Rational(1, tower.indices[k]))
                principal.append(True)
            else:
                s1 = _tidied(as_expr(step[0]._xreplace_evaluated(rule)))
                s0 = as_expr(step[1]._xreplace_evaluated(rule))
                subresultants.append(s1)
                value = _tidied(mul(Integer(-1), s0, pow(s1, Integer(-1))))
                principal.append(False)
            values.append(value)
            rule[tower.variables[k]] = value
        poles.append(as_expr(tower.denominator._xreplace_evaluated(rule)))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return RadicalValues(values, bases, principal, subresultants, poles)
