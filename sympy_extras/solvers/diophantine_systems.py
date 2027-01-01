r"""Systems of Diophantine equations and inequalities, bounded problems,
and linear Diophantine systems with symbolic right-hand sides.

:func:`diophantine_system` gives *all* the integer solutions of a system
of polynomial equations with rational coefficients, with polynomial
inequalities (``<``, ``<=``, ``>``, ``>=``, ``!=``) beside them, as a list
of :class:`IntegerFamily`: points, and families of points parametrised by
integers. The system is reduced step by step, each step keeping every
integer solution (the reason is given with each step):

* an equation in one unknown ``x``: ``x`` is one of its integer roots
  (the linear factors of the polynomial), each substituted in turn;
* an equation ``x = g(y, ...)`` with ``x`` of coefficient ``±1`` and in no
  other term: ``g`` has integer coefficients, so ``x`` is an integer
  whenever the others are, and is eliminated;
* the linear equations: their general integer solution, affine in free
  integer parameters (the column Hermite normal form ``A U = H`` with ``U``
  unimodular, :func:`~sympy_extras.solvers.integers.hermite_normal_form_with_transform`,
  so that the parametrisation is a bijection of ``Z**k`` onto the
  solutions), is substituted in the other equations, which are then
  solved for the parameters;
* an equation which factors: the solutions of the system are the union of
  those of the systems with one factor each (the zero set of ``f*g`` is
  the union of those of ``f`` and ``g``);
* a bounded real solution set: the projection of the real solutions onto
  each unknown ``x`` is computed exactly by quantifier elimination
  (:func:`~sympy_extras.polys.cad.qe.solution_set`, a union of intervals
  with algebraic endpoints); when every projection is bounded the integer
  points lie in the box of the integers of the projections, which are
  checked one by one with exact integer arithmetic (or, for a large box,
  the unknown with the fewest values is fixed and the fibres are bounded
  again). The bound is derived, not guessed: an empty projection proves
  that there is no solution at all, and an unbounded one that this step
  does not apply;
* an equation ``F_1**e_1*...*F_k**e_k = m`` with ``m`` a nonzero integer
  and ``e_1 + ... + e_k >= 2``: each ``F_i`` (a polynomial with integer
  coefficients) takes a value ``d_i`` dividing ``m``, so that the system is
  the union of the systems with the equations ``F_i = d_i`` added, over
  the finitely many ``(d_1, ..., d_k)`` with ``d_1**e_1*...*d_k**e_k = m``
  (``x*y*z = 6``);
* a Gröbner basis for the lexicographic order (over ``QQ``: the same
  complex solutions, hence the same integer ones), which is ``[1]`` when
  there is no solution and has an equation in the last unknown alone when
  the solutions are finitely many over the complex numbers;
* an equation which :func:`~sympy_extras.solvers.diophantine.diophantine`
  solves completely (the quadratics in three or more unknowns, the general
  Pythagorean equation included, by
  :mod:`~sympy_extras.solvers.diophantine_quadratic`): each family
  of its solutions is substituted in the other equations and
  inequalities, which are then solved for its parameters. A family which
  is not polynomial in its parameters (the powers of a unit of a Pell
  equation) can only end the reduction.

Inequalities left over a family (``x > 0`` on a family of a Pell
equation, or over infinitely many points of several parameters) are not
dropped: the family is marked as not ``exact``, its points being solutions
only where the inequalities hold. A problem none of these steps solves
within the time limit of the settings (``settings.timeout``, scaled by
``settings.time_scale``) raises ``NotImplementedError``. Each answer is checked: the points by exact
substitution, the polynomial families by expansion.

:func:`integer_points` lists the integer points of a bounded set defined by
polynomial equations and inequalities (``x**2 + y**2 + z**2 <= 10``),
:func:`linear_system_cases` gives the integer solutions of linear equations
with numeric coefficients and symbolic right-hand sides as cases on the
parameters (``2*x + 4*y = c`` has solutions exactly when ``c/2`` is an
integer), and :func:`integer_solution_set` writes the solutions as a set,
which is how :func:`sympy_extras.assumptions.solve.solve` answers with
``domain=Integers`` or ``domain=Naturals``.

Behaviour decisions (also in ``docs/conventions.md``):

* the parameters of the families are integers ``t0, t1, ...`` (and the
  names of :func:`~sympy_extras.solvers.diophantine.diophantine`: ``t``,
  ``t_0``, ``k``, ``p``, ``q``, ...), renamed when they would print as an
  unknown or a parameter of the problem; a half-line of integers ``t >=
  a`` is ``a + s`` with a parameter ``s`` which is a nonnegative integer
  (``Symbol('s', integer=True, nonnegative=True)``, ``Naturals0`` in the
  sets of :func:`integer_solution_set`);
* the sign flags of the unknowns (``positive``, ``nonnegative``,
  ``negative``, ``nonpositive``, ``nonzero``, ``zero``) are constraints;
  other flags (``even``, ``prime``) are refused (``ValueError``);
* the families may overlap (the cones of a homogeneous ternary quadratic,
  the factors of an equation): the solution set is their union;
* with symbolic right-hand sides, the solvability conditions are written
  ``Contains(r/d, Integers)`` and ``Eq(r, 0)`` with ``r`` a linear
  combination of the right-hand sides: they say the right thing for any
  value of the parameters, integer or not;
* with a symbolic coefficient ``a`` of an unknown the cases are those of
  its vanishing; under ``Ne(a, 0)`` the family is not exact, its integer
  points being those where the unknown solved for is an integer (the
  greatest common divisor of symbolic coefficients has no closed form),
  unless ``a`` is ``1`` or ``-1`` and the rest of the equation has integer
  values for the parameters known to be integers.

Examples
========

>>> from sympy_extras.core import Eq, symbols
>>> from sympy_extras.solvers.diophantine_systems import diophantine_system, integer_points
>>> x, y, z = symbols('x y z')
>>> diophantine_system([x + y - z, x*y - 6, z - 5], [x, y, z])
[IntegerFamily((2, 3, 5)), IntegerFamily((3, 2, 5))]
>>> diophantine_system([x*y*z - 6, x + y + z - 6], [x, y, z])
[IntegerFamily((1, 2, 3)), IntegerFamily((1, 3, 2)), IntegerFamily((2, 1, 3)), IntegerFamily((2, 3, 1)), IntegerFamily((3, 1, 2)), IntegerFamily((3, 2, 1))]
>>> len(integer_points([x**2 + y**2 + z**2 <= 10], [x, y, z]))
147

References
==========

.. [1] H. Cohen, *A Course in Computational Algebraic Number Theory*,
       Springer 1993, section 2.4.3 (Hermite normal forms and the integer
       solutions of linear systems).
.. [2] D. Cox, J. Little, D. O'Shea, *Ideals, Varieties, and Algorithms*,
       4th ed., Springer, 2015, chapter 3 (elimination).
.. [3] G. E. Collins, Quantifier elimination for real closed fields by
       cylindrical algebraic decomposition, LNCS 33 (1975) (the exact
       projections of the bounded sets).
.. [4] L. J. Mordell, *Diophantine Equations*, Academic Press, 1969,
       chapter 1 (finitely many solutions of ``F_1*...*F_k = m`` by the
       divisors of ``m``).
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import gcd, lcm
from typing import Callable, Final, Iterator, Optional, Sequence, Union

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr, ExprLike, as_expr, to_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue, and_, false, to_boolean, true
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Infinity, Integer, NegativeInfinity, Rational
from sympy_extras.core.power import pow as power
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, Ne, Relational, eq, ge, gt, le, lt, ne
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.sets.conditionset import condition_set
from sympy_extras.sets.fancysets import Integers, Naturals0, image_set
from sympy_extras.sets.sets import (Contains, EmptySet, EmptySetClass, FiniteSet, Interval, Set, Union as SetUnion,
    point_set, product_set, union)
from sympy_extras.settings import settings
from sympy_extras._timeout import attempt

__all__ = ['IntegerFamily', 'Statement', 'Solution', 'diophantine_system', 'integer_points', 'linear_system_cases',
           'integer_solution_set', 'families_as_set', 'statements_condition', 'solve_unsupported_equation']

#: an equation (an expression equal to zero, or ``Eq``) or an inequality
Statement = Union[ExprLike, Boolean]
#: the exponents of the unknowns in a monomial
Exponents = tuple[int, ...]
#: a polynomial with integer coefficients, by the exponents of its monomials
IntTerms = dict[Exponents, int]
#: one value for each unknown
Solution = tuple[Expr, ...]

#: the most points of a box checked one by one before an unknown is fixed
_BOX: Final = 20000
#: the most steps of a reduction
_STEPS: Final = 4000
#: the deepest reduction
_DEPTH: Final = 12
#: the most systems a product equal to a constant is split into
_SPLITS: Final = 2000

_RELATIONS: Final = ('==', '!=', '<', '<=', '>', '>=')


class _GiveUp(Exception):
    """The budget of the reduction is spent."""


class _NotPolynomial(Exception):
    """A statement is not polynomial with rational coefficients in the
    unknowns."""


class IntegerFamily:
    """Integer solutions: the values of the unknowns, polynomials (or, for
    a Pell equation, sums of powers of units) in integer ``parameters``,
    for every value of the parameters (a parameter with the flag
    ``nonnegative`` runs over the nonnegative integers). A family without
    parameters is one point. ``exact`` is ``False`` when the inequalities
    of the problem were not resolved on the family: the solutions are then
    the points of the family at which they hold.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import IntegerFamily
    >>> t = symbols('t', integer=True)
    >>> IntegerFamily((2*t + 1, t), (t,))
    IntegerFamily((2*t + 1, t), (t,))
    """

    __slots__ = ('values', 'parameters', 'exact')

    def __init__(self, values: Sequence[Expr], parameters: Sequence[Symbol] = (), exact: bool = True) -> None:
        self.values: Final[tuple[Expr, ...]] = tuple(values)
        self.parameters: Final[tuple[Symbol, ...]] = tuple(parameters)
        self.exact: Final[bool] = exact

    def _key(self) -> tuple[tuple[Expr, ...], tuple[Symbol, ...], bool]:
        return self.values, self.parameters, self.exact

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IntegerFamily) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        values = '(%s)' % ', '.join(str(v) for v in self.values) if len(self.values) != 1 else '(%s,)' % self.values[0]
        if not self.parameters and self.exact:
            return 'IntegerFamily(%s)' % values
        parameters = '(%s)' % ', '.join(str(p) for p in self.parameters) if len(self.parameters) != 1 \
            else '(%s,)' % self.parameters[0]
        return 'IntegerFamily(%s, %s%s)' % (values, parameters, '' if self.exact else ', exact=False')

    @property
    def is_point(self) -> bool:
        return not self.parameters

    def point(self) -> Optional[tuple[int, ...]]:
        """The point as integers, ``None`` for a family with parameters."""
        if self.parameters or not all(isinstance(v, Integer) for v in self.values):
            return None
        return tuple(v.p for v in self.values if isinstance(v, Integer))

    def at(self, values: Sequence[int]) -> Solution:
        """The point of the family at these values of the parameters."""
        rule: dict[Basic, Basic] = {p: Integer(v) for p, v in zip(self.parameters, values)}
        return tuple(expand(as_expr(e._xreplace_evaluated(rule))) for e in self.values)


# ---------------------------------------------------------------------------
# polynomials with integer coefficients

def _polynomial_terms(e: Expr, unknowns: Sequence[Symbol]) -> Optional[dict[Exponents, Fraction]]:
    """The terms of ``e`` as a polynomial with rational coefficients in the
    unknowns; ``None`` when it is not one."""
    if not unknowns:
        if not isinstance(e, Rational):
            return None
        # no term for 0, as below: 0 = 0 was taken for a false equation
        return {(): e.as_fraction()} if e != 0 else {}
    if not e.free_symbols <= set(unknowns):
        return None
    try:
        poly = Poly(e, *unknowns)
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
        return None
    terms: dict[Exponents, Fraction] = {}
    for monomial, c in poly.terms():
        if not isinstance(c, Rational):
            return None
        if c != 0:
            terms[tuple(monomial)] = c.as_fraction()
    return terms


def _integer_terms(terms: dict[Exponents, Fraction], primitive: bool) -> IntTerms:
    """The terms times the least common multiple of the denominators, and
    divided by their greatest common divisor when ``primitive``."""
    scale = lcm(*[c.denominator for c in terms.values()]) if terms else 1
    ints = {m: int(c*scale) for m, c in terms.items()}
    if primitive and ints:
        g = gcd(*ints.values())
        ints = {m: c//g for m, c in ints.items()}
    return ints


def _expr_of(terms: IntTerms, unknowns: Sequence[Symbol]) -> Expr:
    """The polynomial with these terms as an expression."""
    parts: list[Expr] = []
    for m, c in sorted(terms.items(), reverse=True):
        factors: list[Expr] = [Integer(c)]
        for s, e in zip(unknowns, m):
            if e:
                factors.append(power(s, Integer(e)) if e > 1 else s)
        parts.append(mul(*factors))
    return add(*parts) if parts else Integer(0)


def _value(terms: IntTerms, point: Sequence[int]) -> int:
    """The value of the polynomial at an integer point."""
    total = 0
    for m, c in terms.items():
        v = c
        for x, e in zip(point, m):
            if e:
                v *= x**e
        total += v
    return total


def _holds(op: str, v: int) -> bool:
    """Whether ``v op 0``."""
    if op == '==':
        return v == 0
    if op == '!=':
        return v != 0
    if op == '<':
        return v < 0
    if op == '<=':
        return v <= 0
    if op == '>':
        return v > 0
    return v >= 0


def _relation(op: str, e: Expr) -> Boolean:
    """The relation ``e op 0``, evaluated."""
    zero = Integer(0)
    if op == '==':
        return eq(e, zero)
    if op == '!=':
        return ne(e, zero)
    if op == '<':
        return lt(e, zero)
    if op == '<=':
        return le(e, zero)
    if op == '>':
        return gt(e, zero)
    return ge(e, zero)


def _substituted(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    return expand(as_expr(e._xreplace_evaluated(rule))) if rule else e


class _Relation:
    """An inequality ``expr op 0`` (``op`` one of ``!=, <, <=, >, >=``)."""

    __slots__ = ('expr', 'op')

    def __init__(self, expr: Expr, op: str) -> None:
        self.expr: Final[Expr] = expr
        self.op: Final[str] = op

    def formula(self) -> Boolean:
        return _relation(self.op, self.expr)

    def substituted(self, rule: dict[Basic, Basic]) -> _Relation:
        return _Relation(_substituted(self.expr, rule), self.op)

    def __repr__(self) -> str:
        return '%s %s 0' % (self.expr, self.op)


def _split_statement(statement: Statement) -> list[tuple[Expr, str]]:
    """The relations ``e op 0`` of a statement: an expression (equal to
    zero), a relation, or a conjunction of them."""
    if isinstance(statement, bool):
        statement = to_boolean(statement)
    elif isinstance(statement, (int, Fraction, Expr)):
        return [(to_expr(statement), '==')]
    if isinstance(statement, BooleanTrue):
        return []
    if isinstance(statement, BooleanFalse):
        return [(Integer(1), '==')]
    if isinstance(statement, And):
        found: list[tuple[Expr, str]] = []
        for a in statement.args:
            if not isinstance(a, Boolean):
                raise TypeError('a conjunction of relations is expected, got %s' % (statement,))
            found.extend(_split_statement(a))
        return found
    if isinstance(statement, Relational):
        lhs, rhs = statement.lhs, statement.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            raise TypeError('a relation between expressions is expected, got %s' % (statement,))
        difference = expand(add(lhs, mul(Integer(-1), rhs)))
        ops: dict[type[Relational], str] = {Eq: '==', Ne: '!=', Lt: '<', Le: '<=', Gt: '>', Ge: '>='}
        for kind, op in ops.items():
            if isinstance(statement, kind):
                return [(difference, op)]
    raise TypeError('an equation, an inequality or a conjunction of them is expected, got %s' % (statement,))


#: the flags of a sign and the relations to zero they state
_SIGN_FLAGS: Final[dict[tuple[str, bool], str]] = {
    ('positive', True): '>', ('positive', False): '<=', ('negative', True): '<', ('negative', False): '>=',
    ('nonnegative', True): '>=', ('nonnegative', False): '<', ('nonpositive', True): '<=',
    ('nonpositive', False): '>', ('nonzero', True): '!=', ('nonzero', False): '==', ('zero', True): '==',
    ('zero', False): '!='}
#: the flags which an integer has, and say nothing more
_HARMLESS_FLAGS: Final = frozenset({'integer', 'rational', 'real', 'extended_real', 'complex', 'finite',
                                    'algebraic', 'commutative', 'hermitian', 'infinite', 'noninteger',
                                    'irrational', 'transcendental', 'imaginary', 'extended_positive',
                                    'extended_negative', 'extended_nonnegative', 'extended_nonpositive',
                                    'extended_nonzero'})


def _flag_relations(u: Symbol) -> Optional[list[str]]:
    """The relations ``u op 0`` the sign flags of an unknown state;
    ``None`` for a flag which is no sign (``even``, ``prime``) or which
    contradicts an integer (``noninteger``)."""
    found: list[str] = []
    for name, value in sorted(u.given_assumptions.items()):
        op = _SIGN_FLAGS.get((name, value))
        if op is not None:
            found.append(op)
            continue
        if name not in _HARMLESS_FLAGS:
            return None
        if value is (name in ('noninteger', 'irrational', 'transcendental', 'imaginary', 'infinite')):
            # a flag which no integer has
            return None
    return found


# ---------------------------------------------------------------------------
# the integers of a set of real numbers

def _first_integer(e: Expr, open_: bool, up: bool) -> Optional[int]:
    """The least integer ``>= e`` (``> e`` if open) when ``up``, the
    greatest ``<= e`` (``< e``) otherwise, for a rational number or a real
    root; ``None`` for anything else."""
    from sympy_extras.polys.cad.indexedroot import algebraic_of
    from sympy_extras.polys.cad.samplepoints import floor_scaled
    a = algebraic_of(e)
    if a is None:
        return None
    if a.is_rational:
        value = a.rational_value()
        if value.denominator == 1:
            n = value.numerator
            if not open_:
                return n
            return n + 1 if up else n - 1
    f = floor_scaled(a, 0)
    return f + 1 if up else f


#: the integers ``low, ..., high`` of a piece of a set (``high < low`` for none)
IntRange = tuple[int, int]


def _integer_ranges(s: Set) -> Optional[list[IntRange]]:
    """The integers of a union of intervals and points with exact
    endpoints, as ranges ``(low, high)`` sorted and disjoint; ``None`` when
    the set is unbounded (or not such a union)."""
    pieces: list[IntRange] = []
    if isinstance(s, EmptySetClass):
        return []
    if isinstance(s, SetUnion):
        for part in s.args:
            if not isinstance(part, Set):
                return None
            inner = _integer_ranges(part)
            if inner is None:
                return None
            pieces.extend(inner)
    elif isinstance(s, FiniteSet):
        for e in s.elements:
            if isinstance(e, Rational):
                if e.q == 1:
                    pieces.append((e.p, e.p))
            elif _first_integer(e, False, True) is None:
                return None
    elif isinstance(s, Interval):
        if isinstance(s.start, (Infinity, NegativeInfinity)) or isinstance(s.end, (Infinity, NegativeInfinity)):
            return None
        low = _first_integer(s.start, s.left_open, True)
        high = _first_integer(s.end, s.right_open, False)
        if low is None or high is None:
            return None
        pieces.append((low, high))
    else:
        return None
    merged: list[IntRange] = []
    for low, high in sorted(p for p in pieces if p[0] <= p[1]):
        if merged and low <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _count(ranges: Sequence[IntRange]) -> int:
    return sum(high - low + 1 for low, high in ranges)


def _members(ranges: Sequence[IntRange]) -> list[int]:
    return [v for low, high in ranges for v in range(low, high + 1)]


def _real_projection(formula: Boolean, x: Symbol, others: Sequence[Symbol]) -> Optional[Set]:
    """The values of ``x`` at the real points of the formula, exactly (by a
    cylindrical algebraic decomposition, within a tenth of the time limit);
    ``None`` when it is not computed."""
    from sympy_extras.polys.cad.qe import solution_set
    seconds = None if settings.timeout is None else settings.timeout/10
    quantifiers: list[tuple[str, list[Symbol]]] = [('exists', list(others))] if others else []
    return attempt(lambda: solution_set(formula, x, quantifiers), seconds, native=True)


# ---------------------------------------------------------------------------
# the linear systems

def _hermite_solution(A: list[list[int]], b: Sequence[Expr], parameters: Sequence[Symbol]
                      ) -> tuple[list[Boolean], list[Expr], int]:
    """The integer solutions of ``A x = b`` (``b`` expressions in
    parameters of the problem): the conditions on ``b`` for a solution,
    the values of ``x`` in the integer parameters (the first of
    ``parameters``, as many as the third value says), by the column
    Hermite normal form ``A U = H``: ``x = U y`` with ``H y = b``, solved
    by forward substitution, the entries of ``y`` at the zero columns of
    ``H`` free. A condition which is ``false`` means no solution."""
    from sympy_extras.solvers.integers import hermite_normal_form_with_transform
    n = len(A[0])
    H, U = hermite_normal_form_with_transform(A)
    y: list[Optional[Expr]] = [None]*n
    conditions: list[Boolean] = []
    for i in range(len(A)):
        pivot = next((j for j in range(n) if H[i][j] != 0 and all(H[r][j] == 0 for r in range(i))), None)
        terms: list[Expr] = [b[i]]
        for j in range(n):
            known = y[j]
            if known is not None and H[i][j]:
                terms.append(mul(Integer(-H[i][j]), known))
        residual = expand(add(*terms))
        if pivot is None:
            conditions.append(eq(residual, Integer(0)))
            continue
        quotient = expand(mul(Rational(1, H[i][pivot]), residual))
        conditions.append(Contains(quotient, Integers) if not isinstance(quotient, Rational)
                          else (true if quotient.q == 1 else false))
        y[pivot] = quotient
    free = 0
    values_y: list[Expr] = []
    for j in range(n):
        known = y[j]
        if known is None:
            values_y.append(parameters[free])
            free += 1
        else:
            values_y.append(known)
    values = [expand(add(*[mul(Integer(U[i][j]), values_y[j]) for j in range(n) if U[i][j]]))
              for i in range(n)]
    return [c for c in conditions if c is not true], values, free


# ---------------------------------------------------------------------------
# the solutions of one equation by diophantine

def _diophantine_families(e: Expr, unknowns: Sequence[Symbol], taken: set[str]) -> Optional[list[IntegerFamily]]:
    """All the integer solutions of ``e = 0`` by the solvers of
    :mod:`~sympy_extras.solvers.diophantine`, for each factor; ``None``
    when a factor has no solver whose answer is complete. The quadratics in
    three or more unknowns, the general Pythagorean equation included, are
    solved completely by :mod:`~sympy_extras.solvers.diophantine_quadratic`
    (or refused with ``NotImplementedError``)."""
    from sympy_extras.solvers import diophantine as dio
    from sympy_extras.solvers.diophantine_quadratic import handles_quadratic
    complete = {dio.LINEAR, dio.UNIVARIATE, dio.BINARY_QUADRATIC, dio.HOMOGENEOUS_TERNARY_QUADRATIC,
                dio.HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL, dio.GENERAL_SUM_OF_SQUARES,
                dio.GENERAL_SUM_OF_EVEN_POWERS, dio.CUBIC_THUE, dio.BINARY_FORM, dio.GENERAL_PYTHAGOREAN}
    try:
        whole = dio.DiophantineEquation(e, unknowns)
    except (TypeError, ValueError):
        return None
    if whole.kind == dio.GENERAL_SUM_OF_SQUARES:
        # (factoring such expressions may hang, as diophantine says)
        factors = [whole.equation]
    else:
        factors = [f for f, _ in factor_list(whole.equation, *unknowns)[1]]
    names = taken | {u.name for u in unknowns}
    families: list[IntegerFamily] = []
    for f in factors:
        own = [u for u in unknowns if f.has(u)]
        if not own:
            continue
        try:
            equation = dio.DiophantineEquation(f, own)
        except (TypeError, ValueError):
            return None
        if equation.kind not in complete and not handles_quadratic(equation):
            return None
        name = 't'
        while name in names:
            name += '_'
        try:
            solutions = dio._solve(equation, Symbol(name, integer=True))
        except NotImplementedError:
            return None
        if equation.kind in (dio.GENERAL_SUM_OF_SQUARES, dio.GENERAL_SUM_OF_EVEN_POWERS):
            # the solvers give the representations in increasing nonnegative values
            signed: set[Solution] = set()
            for s in solutions:
                ints = [v.p for v in s if isinstance(v, Integer)]
                if len(ints) != len(s):
                    return None
                signed.update(tuple(Integer(v) for v in p) for p in dio.signed_permutations(ints))
            solutions = signed
        for s in sorted(solutions, key=lambda v: tuple(default_sort_key(e) for e in v)):
            values = [s[own.index(u)] if u in own else u for u in unknowns]
            parameters = sorted({p for v in values for p in v.free_symbols if isinstance(p, Symbol)},
                                key=default_sort_key)
            families.append(IntegerFamily(values, parameters))
    if not factors or _polynomial_terms(e, unknowns) is None:
        return None
    zero = tuple(Integer(0) for _ in unknowns)
    if expand(as_expr(e._xreplace_evaluated(dict(zip(unknowns, zero))))) == 0:
        # (diophantine adds the null solution where the solvers forget it)
        families.append(IntegerFamily(zero))
    # every family is checked: the points exactly, the polynomial families by expansion
    for family in families:
        rule: dict[Basic, Basic] = {u: v for u, v in zip(unknowns, family.values)}
        if family.parameters and any(_polynomial_terms(v, family.parameters) is None for v in family.values):
            continue
        if expand(as_expr(e._xreplace_evaluated(rule))) != 0:
            return None
    return families


# ---------------------------------------------------------------------------
# the reduction

#: a step of the reduction: the equations, the inequalities, the unknowns, the depth
_Step = Callable[[list[Expr], list[_Relation], Sequence[Symbol], int], Optional[list[IntegerFamily]]]


class _Solver:
    """The step by step reduction of a system (see the module docstring)."""

    def __init__(self, taken: set[str]) -> None:
        self.taken: Final[set[str]] = taken
        self.steps = 0
        self.counter = 0
        self.reduced: set[tuple[str, ...]] = set()

    def parameter(self, nonnegative: bool = False) -> Symbol:
        """A new integer parameter."""
        while True:
            name = ('s%d' if nonnegative else 't%d') % self.counter
            self.counter += 1
            if name not in self.taken:
                break
        if nonnegative:
            return Symbol(name, integer=True, nonnegative=True)
        return Symbol(name, integer=True)

    # ------------------------------------------------------------------

    def _normalized(self, eqs: Sequence[Expr], rels: Sequence[_Relation], unknowns: Sequence[Symbol]
                    ) -> Optional[tuple[list[Expr], list[_Relation]]]:
        """The equations as primitive polynomials with integer coefficients
        and the inequalities with integer coefficients, those between
        numbers decided; ``None`` when one of them is false."""
        new_eqs: list[Expr] = []
        seen: set[tuple[tuple[Exponents, int], ...]] = set()
        for e in eqs:
            terms = _polynomial_terms(expand(e), unknowns)
            if terms is None:
                raise _NotPolynomial(str(e))
            if not terms:
                continue
            if list(terms) == [tuple(0 for _ in unknowns)]:
                return None
            ints = _integer_terms(terms, True)
            if ints[max(ints)] < 0:
                ints = {m: -c for m, c in ints.items()}
            key = tuple(sorted(ints.items()))
            if key in seen:
                continue
            seen.add(key)
            new_eqs.append(_expr_of(ints, unknowns))
        new_rels: list[_Relation] = []
        for r in rels:
            terms = _polynomial_terms(expand(r.expr), unknowns)
            if terms is None:
                raise _NotPolynomial(str(r.expr))
            if not terms or list(terms) == [tuple(0 for _ in unknowns)]:
                value = terms.get(tuple(0 for _ in unknowns), Fraction(0))
                if not _holds(r.op, 0 if value == 0 else (1 if value > 0 else -1)):
                    return None
                continue
            new_rels.append(_Relation(_expr_of(_integer_terms(terms, False), unknowns), r.op))
        return new_eqs, new_rels

    def solve(self, eqs: Sequence[Expr], rels: Sequence[_Relation], unknowns: Sequence[Symbol],
              depth: int = 0) -> Optional[list[IntegerFamily]]:
        """The integer solutions of the system in the unknowns, ``None``
        when the reduction does not end."""
        self.steps += 1
        if self.steps > _STEPS or depth > _DEPTH:
            raise _GiveUp()
        normal = self._normalized(eqs, rels, unknowns)
        if normal is None:
            return []
        equations, relations = normal
        if not unknowns:
            return [IntegerFamily(())]
        used = [u for u in unknowns if any(e.has(u) for e in equations) or any(r.expr.has(u) for r in relations)]
        if len(used) < len(unknowns):
            # the unknowns which occur nowhere are free
            if not used:
                return [IntegerFamily(list(unknowns), list(unknowns))]
            inner = self.solve(equations, relations, used, depth)
            if inner is None:
                return None
            return [_composed(list(unknowns), used, f, [u for u in unknowns if u not in used]) for f in inner]
        first: tuple[_Step, ...] = (self._by_univariate, self._by_unit, self._by_linear)
        for step in first:
            found = step(equations, relations, unknowns, depth)
            if found is not None:
                return found
        if not equations:
            found = self._by_bounds(equations, relations, unknowns, depth)
            if found is not None:
                return found
            return self._by_inequalities(relations, unknowns)
        steps: tuple[_Step, ...]
        if len(equations) == 1 and not relations:
            steps = (self._by_diophantine, self._by_product, self._by_bounds)
        else:
            steps = (self._by_factors, self._by_bounds, self._by_product, self._by_groebner, self._by_diophantine)
        for step in steps:
            found = step(equations, relations, unknowns, depth)
            if found is not None:
                return found
        return None

    def _reduced(self, unknowns: Sequence[Symbol], mapping: Sequence[Expr], inner: Sequence[Symbol],
                 eqs: Sequence[Expr], rels: Sequence[_Relation], depth: int) -> Optional[list[IntegerFamily]]:
        """The solutions with the unknowns replaced by ``mapping``,
        expressions in the ``inner`` unknowns, which are solved for."""
        rule: dict[Basic, Basic] = {u: m for u, m in zip(unknowns, mapping) if u is not m}
        found = self.solve([_substituted(e, rule) for e in eqs], [r.substituted(rule) for r in rels], inner,
                           depth + 1)
        if found is None:
            return None
        return [_composed(mapping, inner, f) for f in found]

    # ------------------------------------------------------------------
    # the steps; each returns None when it does not apply or does not end

    def _by_univariate(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                       depth: int) -> Optional[list[IntegerFamily]]:
        """An equation in one unknown: its integer roots."""
        for e in eqs:
            free = [u for u in unknowns if e.has(u)]
            if len(free) != 1:
                continue
            x = free[0]
            rest = [f for f in eqs if f is not e]
            others = [u for u in unknowns if u != x]
            results: list[IntegerFamily] = []
            for r in _integer_roots(e, x):
                mapping = [Integer(r) if u == x else u for u in unknowns]
                found = self._reduced(unknowns, mapping, others, rest, rels, depth)
                if found is None:
                    return None
                results.extend(found)
            return results
        return None

    def _by_unit(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                 depth: int) -> Optional[list[IntegerFamily]]:
        """An equation ``±x + g = 0`` with ``x`` in no term of ``g``: ``x =
        ∓g`` is an integer for integer values of the others."""
        for e in eqs:
            terms = _polynomial_terms(e, unknowns)
            if terms is None:
                continue
            for i, x in enumerate(unknowns):
                unit = tuple(1 if j == i else 0 for j in range(len(unknowns)))
                c = terms.get(unit)
                if c not in (Fraction(1), Fraction(-1)) or any(m[i] and m != unit for m in terms):
                    continue
                if any(t.denominator != 1 for t in terms.values()):
                    continue
                rest_terms = {m: int(v) for m, v in terms.items() if m != unit}
                value = expand(mul(Integer(-1 if c == 1 else 1), _expr_of(rest_terms, unknowns)))
                others = [u for u in unknowns if u != x]
                mapping = [value if u == x else u for u in unknowns]
                return self._reduced(unknowns, mapping, others, [f for f in eqs if f is not e], rels, depth)
        return None

    def _by_linear(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                   depth: int) -> Optional[list[IntegerFamily]]:
        """The linear equations: their general integer solution
        substituted in the rest."""
        linear: list[Expr] = []
        A: list[list[int]] = []
        b: list[Expr] = []
        n = len(unknowns)
        for e in eqs:
            terms = _polynomial_terms(e, unknowns)
            if terms is None or any(sum(m) > 1 for m in terms) or any(t.denominator != 1 for t in terms.values()):
                continue
            linear.append(e)
            A.append([int(terms.get(tuple(1 if j == i else 0 for j in range(n)), Fraction(0))) for i in range(n)])
            b.append(Integer(-int(terms.get(tuple(0 for _ in range(n)), Fraction(0)))))
        if not linear:
            return None
        parameters = [self.parameter() for _ in range(n)]
        conditions, values, free = _hermite_solution(A, b, parameters)
        if conditions:
            # (the conditions of numbers are decided: one is false)
            return []
        inner = parameters[:free]
        return self._reduced(unknowns, values, inner, [e for e in eqs if all(e is not f for f in linear)], rels,
                             depth)

    def _by_factors(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                    depth: int) -> Optional[list[IntegerFamily]]:
        """An equation which factors: the union over its factors."""
        for e in eqs:
            factors = [f for f, _ in factor_list(e, *unknowns)[1]]
            if len(factors) < 2:
                continue
            rest = [f for f in eqs if f is not e]
            results: list[IntegerFamily] = []
            for f in factors:
                found = self.solve(rest + [f], rels, unknowns, depth + 1)
                if found is None:
                    return None
                results.extend(found)
            return results
        return None

    def _by_bounds(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                   depth: int) -> Optional[list[IntegerFamily]]:
        """A bounded set of real solutions: the integers of the box of
        its projections."""
        formula = and_(*[eq(e, Integer(0)) for e in eqs], *[r.formula() for r in rels])
        if formula is false:
            return []
        ranges: list[list[IntRange]] = []
        for x in unknowns:
            projection = _real_projection(formula, x, [u for u in unknowns if u != x])
            if projection is None:
                return None
            ints = _integer_ranges(projection)
            if ints is None:
                return None
            if not ints:
                return []
            ranges.append(ints)
        counts = [_count(r) for r in ranges]
        size = 1
        for c in counts:
            size *= c
        if size <= _BOX:
            compiled_eqs = [_integer_terms(_checked_terms(e, unknowns), True) for e in eqs]
            compiled_rels = [(_integer_terms(_checked_terms(r.expr, unknowns), False), r.op) for r in rels]
            points: list[IntegerFamily] = []
            for point in product(*[_members(r) for r in ranges]):
                if all(_value(t, point) == 0 for t in compiled_eqs) and \
                        all(_holds(op, _value(t, point)) for t, op in compiled_rels):
                    points.append(IntegerFamily([Integer(v) for v in point]))
            return points
        i = min(range(len(unknowns)), key=lambda k: counts[k])
        if counts[i] > _BOX or len(unknowns) == 1:
            return None
        x = unknowns[i]
        others = [u for u in unknowns if u != x]
        results: list[IntegerFamily] = []
        for v in _members(ranges[i]):
            mapping = [Integer(v) if u == x else u for u in unknowns]
            found = self._reduced(unknowns, mapping, others, eqs, rels, depth)
            if found is None:
                return None
            results.extend(found)
        return results

    def _by_product(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                    depth: int) -> Optional[list[IntegerFamily]]:
        """An equation ``F_1**e_1*...*F_k**e_k = m``, ``m`` a nonzero
        integer: each ``F_i`` divides ``m``."""
        zero = tuple(0 for _ in unknowns)
        for e in eqs:
            terms = _polynomial_terms(e, unknowns)
            if terms is None or zero not in terms:
                continue
            constant = terms[zero]
            if constant.denominator != 1:
                continue
            P = _expr_of({m: int(c) for m, c in terms.items() if m != zero}, unknowns)
            content, factors = factor_list(P, *unknowns)
            if sum(int(as_expr(k)) for _, k in factors) < 2 or not isinstance(content, Integer):
                continue
            pieces: list[tuple[IntTerms, int]] = []
            for f, k in factors:
                f_terms = _polynomial_terms(f, unknowns)
                if f_terms is None or any(c.denominator != 1 for c in f_terms.values()):
                    break
                pieces.append(({m: int(c) for m, c in f_terms.items()}, int(as_expr(k))))
            else:
                target = -int(constant)
                if target % content.p:
                    return []
                assignments = list(_factorisations(target//content.p, [k for _, k in pieces]))
                if len(assignments) > _SPLITS:
                    continue
                rest = [f for f in eqs if f is not e]
                results: list[IntegerFamily] = []
                for assignment in assignments:
                    added = [_expr_of({**t, zero: t.get(zero, 0) - d}, unknowns) for (t, _), d in zip(pieces, assignment)]
                    found = self.solve(rest + added, rels, unknowns, depth + 1)
                    if found is None:
                        return None
                    results.extend(found)
                return results
        return None

    def _by_groebner(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                     depth: int) -> Optional[list[IntegerFamily]]:
        """The reduced Gröbner basis for the lexicographic order, which has
        the same solutions."""
        from sympy_extras.polys.ideals import Ideal
        key = tuple(sorted(str(e) for e in eqs)) + ('|',) + tuple(u.name for u in unknowns)
        if len(eqs) < 2 or key in self.reduced:
            return None
        self.reduced.add(key)
        seconds = None if settings.timeout is None else settings.timeout/10

        def basis() -> list[Expr]:
            ideal = Ideal(list(eqs), *unknowns, domain=QQ)
            return [ideal.to_expr(g) for g in ideal.groebner_basis('lex')]

        found = attempt(basis, seconds, native=True)
        if found is None:
            return None
        if any(isinstance(g, Rational) and g != 0 for g in found):
            return []
        normal = self._normalized(found, [], unknowns)
        if normal is None:
            return []
        new_key = tuple(sorted(str(e) for e in normal[0])) + ('|',) + tuple(u.name for u in unknowns)
        if new_key == key:
            return None
        self.reduced.add(new_key)
        return self.solve(normal[0], rels, unknowns, depth + 1)

    def _by_diophantine(self, eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol],
                        depth: int) -> Optional[list[IntegerFamily]]:
        """An equation which diophantine solves completely: its families
        substituted in the rest."""
        order = sorted(eqs, key=lambda e: (len([u for u in unknowns if e.has(u)]), _degree(e, unknowns)))
        for e in order:
            own = [u for u in unknowns if e.has(u)]
            families = _diophantine_families(e, own, self.taken | {u.name for u in unknowns})
            if families is None:
                continue
            found = self._through_families(families, own, unknowns, [f for f in eqs if f is not e], rels, depth)
            if found is not None:
                return found
        return None

    def _through_families(self, families: Sequence[IntegerFamily], own: Sequence[Symbol],
                          unknowns: Sequence[Symbol], rest: list[Expr], rels: list[_Relation],
                          depth: int) -> Optional[list[IntegerFamily]]:
        """The solutions on each family of the unknowns ``own`` of an
        equation: the other equations and the inequalities solved for its
        parameters."""
        results: list[IntegerFamily] = []
        for family in families:
            # (the parameters made apart from those of the other families and of the unknowns, which may be
            # parameters of an outer family named as diophantine names them: t_0, k, p, q)
            apart: dict[Basic, Basic] = {p: _fresh(p) for p in family.parameters if p not in unknowns}
            family = IntegerFamily([_substituted(v, apart) for v in family.values],
                                   [_as_symbol(apart.get(p, p)) for p in family.parameters], family.exact)
            mapping = [family.values[own.index(u)] if u in own else u for u in unknowns]
            inner = sorted({p for m in mapping for p in m.free_symbols if isinstance(p, Symbol)},
                           key=default_sort_key)
            if not all(_polynomial_terms(m, inner) is not None for m in mapping):
                # (the powers of a unit of a Pell equation: nothing can be substituted)
                if rest:
                    return None
                results.append(IntegerFamily(mapping, inner, not rels))
                continue
            try:
                found = self._reduced(unknowns, mapping, inner, rest, rels, depth)
            except _NotPolynomial:
                return None
            if found is None:
                return None
            results.extend(found)
        return results

    def _by_inequalities(self, rels: list[_Relation], unknowns: Sequence[Symbol]) -> Optional[list[IntegerFamily]]:
        """Inequalities whose real solutions are unbounded: in one unknown,
        the integers of the intervals (a half-line ``x >= a`` is ``a + s``
        for nonnegative ``s``); in several, the unknowns themselves under
        the inequalities."""
        if len(unknowns) != 1:
            return [IntegerFamily(list(unknowns), list(unknowns), False)]
        x = unknowns[0]
        found = _real_projection(and_(*[r.formula() for r in rels]), x, [])
        if found is None:
            return None
        pieces = list(found.args) if isinstance(found, SetUnion) else [found]
        results: list[IntegerFamily] = []
        for piece in pieces:
            if not isinstance(piece, Set):
                return None
            bounded = _integer_ranges(piece)
            if bounded is not None:
                if _count(bounded) > _BOX:
                    return None
                results.extend(IntegerFamily([Integer(v)]) for v in _members(bounded))
                continue
            if not isinstance(piece, Interval):
                return None
            unbounded_below = isinstance(piece.start, NegativeInfinity)
            unbounded_above = isinstance(piece.end, Infinity)
            if unbounded_below and unbounded_above:
                t = self.parameter()
                results.append(IntegerFamily([t], [t]))
                continue
            s = self.parameter(True)
            if unbounded_above:
                low = _first_integer(piece.start, piece.left_open, True)
                if low is None:
                    return None
                results.append(IntegerFamily([add(Integer(low), s)], [s]))
            else:
                high = _first_integer(piece.end, piece.right_open, False)
                if high is None:
                    return None
                results.append(IntegerFamily([add(Integer(high), mul(Integer(-1), s))], [s]))
        return results


def _checked_terms(e: Expr, unknowns: Sequence[Symbol]) -> dict[Exponents, Fraction]:
    terms = _polynomial_terms(e, unknowns)
    if terms is None:
        raise _NotPolynomial(str(e))
    return terms


def _degree(e: Expr, unknowns: Sequence[Symbol]) -> int:
    terms = _polynomial_terms(e, unknowns)
    return max((sum(m) for m in terms), default=0) if terms is not None else 0


def _composed(mapping: Sequence[Expr], inner: Sequence[Symbol], family: IntegerFamily,
              free: Sequence[Symbol] = ()) -> IntegerFamily:
    """The family of the outer unknowns: ``mapping`` (expressions in the
    ``inner`` unknowns) at the values of an inner family; the ``free``
    unknowns of the mapping are parameters too."""
    rule: dict[Basic, Basic] = {u: v for u, v in zip(inner, family.values) if u is not v}
    values = [_substituted(m, rule) for m in mapping]
    return IntegerFamily(values, list(family.parameters) + list(free), family.exact)


def _integer_roots(e: Expr, x: Symbol) -> list[int]:
    """The integer roots of a polynomial in ``x`` with integer
    coefficients, from its linear factors."""
    roots: list[int] = []
    for f, _ in factor_list(e, x)[1]:
        coefficients = Poly(f, x).all_coeffs()
        if len(coefficients) == 2:
            a, c = coefficients
            if isinstance(a, Integer) and isinstance(c, Integer) and c.p % a.p == 0:
                roots.append(-c.p//a.p)
    return sorted(set(roots))


def _divisors(n: int) -> list[int]:
    """The positive divisors of ``n != 0``."""
    from sympy_extras.ntheory.factor_ import divisors
    return [int(d) for d in divisors(abs(n))]


def _factorisations(m: int, exponents: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """The tuples ``(d_1, ..., d_k)`` of integers with ``d_1**e_1*...*
    d_k**e_k = m`` for ``m != 0``."""
    if not exponents:
        if m == 1:
            yield ()
        return
    e = exponents[0]
    for d in _divisors(m):
        if m % d**e:
            continue
        for sign in (1, -1):
            rest = m//(sign*d)**e
            for tail in _factorisations(rest, exponents[1:]):
                yield (sign*d,) + tail


# ---------------------------------------------------------------------------
# the public functions

def _statements(equations: Union[Statement, Sequence[Statement]]) -> list[Statement]:
    if isinstance(equations, (Basic, bool, int, float, Fraction)):
        return [equations]
    return list(equations)


def _prepared(statements: Sequence[Statement], symbols: Optional[Sequence[Symbol]]
              ) -> tuple[list[Symbol], list[Dummy], list[Expr], list[_Relation]]:
    """The unknowns, their integer stand-ins, the equations and the
    inequalities on the stand-ins (the sign flags of the unknowns among
    them); ``TypeError`` for a statement which is not polynomial with
    rational coefficients in the unknowns, ``ValueError`` for a flag of
    an unknown which is no sign."""
    relations: list[tuple[Expr, str]] = []
    for s in statements:
        relations.extend(_split_statement(s))
    found: set[Symbol] = set()
    for e, _ in relations:
        found |= {s for s in e.free_symbols if isinstance(s, Symbol)}
    unknowns = list(symbols) if symbols is not None else sorted(found, key=default_sort_key)
    if not unknowns:
        raise ValueError('no unknown to solve for')
    stand_ins = [Dummy(u.name, integer=True) for u in unknowns]
    rule: dict[Basic, Basic] = {u: d for u, d in zip(unknowns, stand_ins)}
    eqs: list[Expr] = []
    rels: list[_Relation] = []
    for u, d in zip(unknowns, stand_ins):
        ops = _flag_relations(u)
        if ops is None:
            raise ValueError('the flags of %s are not only those of a sign' % (u,))
        relations.extend((u, op) for op in ops)
    for e, op in relations:
        replaced = _substituted(e, rule)
        if _polynomial_terms(replaced, stand_ins) is None:
            raise TypeError('%s is not a polynomial with rational coefficients in %s' % (e, unknowns))
        if op == '==':
            eqs.append(replaced)
        else:
            rels.append(_Relation(replaced, op))
    return unknowns, stand_ins, eqs, rels


def _renamed(families: Sequence[IntegerFamily], taken: set[str]) -> list[IntegerFamily]:
    """The families with their parameters named for printing: the names of
    :func:`~sympy_extras.solvers.diophantine.diophantine` (``t``, ``k``,
    ``p``, ``q``, ...) are kept; the stand-ins of the unknowns, the
    parameters of the reduction and those with the name of an unknown or
    of another parameter are renamed ``t0``, ``t1``, ... (``s0``, ... for
    the nonnegative ones)."""
    result: list[IntegerFamily] = []
    for family in families:
        kept: set[str] = set()
        rule: dict[Basic, Basic] = {}
        renamed: list[Symbol] = []
        for p in family.parameters:
            if p.name in taken or p.name in kept or _generated(p.name):
                renamed.append(p)
                continue
            kept.add(p.name)
            if isinstance(p, Dummy):
                rule[p] = _integer_symbol(p.name, p.is_nonnegative is True)
        used = taken | kept
        counters = {True: 0, False: 0}
        for p in renamed:
            nonnegative = p.is_nonnegative is True
            while True:
                name = ('s%d' if nonnegative else 't%d') % counters[nonnegative]
                counters[nonnegative] += 1
                if name not in used:
                    break
            used.add(name)
            rule[p] = _integer_symbol(name, nonnegative)
        parameters = [_as_symbol(rule.get(p, p)) for p in family.parameters]
        values = [_substituted(v, rule) for v in family.values]
        result.append(IntegerFamily(values, parameters, family.exact))
    return result


def _integer_symbol(name: str, nonnegative: bool) -> Symbol:
    return Symbol(name, integer=True, nonnegative=True) if nonnegative else Symbol(name, integer=True)


def _fresh(p: Symbol) -> Dummy:
    """A parameter like ``p``, distinct from every other symbol."""
    if p.is_nonnegative is True:
        return Dummy(p.name, integer=True, nonnegative=True)
    return Dummy(p.name, integer=True)


def _generated(name: str) -> bool:
    """Whether the name is one of :meth:`_Solver.parameter` (``t3``,
    ``s0``), renamed from ``0`` in each family."""
    return len(name) > 1 and name[0] in 'st' and name[1:].isdigit()


def _as_symbol(b: Basic) -> Symbol:
    if not isinstance(b, Symbol):
        raise TypeError('a symbol is expected, got %s' % (b,))
    return b


def _parameter_values(family: IntegerFamily, point: tuple[Expr, ...]) -> Optional[tuple[int, ...]]:
    """Values of the parameters of a family at which it is the point:
    for one parameter the integer roots of a coordinate minus its value,
    for several the zero values and a small box; ``None`` when none is
    found (which proves nothing)."""
    k = len(family.parameters)
    lowest = [0 if p.is_nonnegative is True else -2 for p in family.parameters]
    trials: list[tuple[int, ...]] = []
    if k == 1:
        t = family.parameters[0]
        for value, target in zip(family.values, point):
            difference = expand(add(value, mul(Integer(-1), target)))
            if difference.has(t):
                try:
                    trials = [(r,) for r in _integer_roots(difference, t) if r >= lowest[0]]
                except BasePolynomialError:
                    return None
                break
    else:
        trials = [tuple(v) for v in product(*[range(lo, 3) for lo in lowest])]
    for values in trials:
        if family.at(values) == point:
            return values
    return None


def _deduplicated(families: Sequence[IntegerFamily]) -> list[IntegerFamily]:
    """The families without repetitions, the points first (sorted); a
    point which lies on an exact family with parameters is dropped (every
    solution in one family where possible: ``(0, 0, 0)`` beside ``(t, t,
    t)``)."""
    seen: set[IntegerFamily] = set()
    points: list[IntegerFamily] = []
    others: list[IntegerFamily] = []
    for f in families:
        if f in seen:
            continue
        seen.add(f)
        (points if f.is_point and f.exact else others).append(f)
    covering = [f for f in others if f.exact and f.parameters]
    points = [f for f in points if not any(_parameter_values(g, f.values) is not None for g in covering)]
    points.sort(key=lambda f: [default_sort_key(v) for v in f.values])
    return points + others


def _run(eqs: list[Expr], rels: list[_Relation], unknowns: Sequence[Symbol], taken: set[str]
         ) -> Optional[list[IntegerFamily]]:
    """The reduction of the system, within the time limit of the settings;
    ``None`` when it does not end."""
    solver = _Solver(taken)

    def reduction() -> Optional[list[IntegerFamily]]:
        try:
            return solver.solve(eqs, rels, unknowns)
        except (_GiveUp, _NotPolynomial):
            return None

    return attempt(reduction, settings.timeout, native=True)


def diophantine_system(equations: Union[Statement, Sequence[Statement]],
                       symbols: Optional[Sequence[Symbol]] = None) -> list[IntegerFamily]:
    """All the integer solutions of a system of polynomial equations with
    rational coefficients and of polynomial inequalities, as a list of
    :class:`IntegerFamily` (points first, sorted) whose values are in the
    order of ``symbols`` (by default the free symbols, sorted).

    An expression is an equation ``e = 0``; the relations ``Eq``, ``Ne``,
    ``<``, ``<=``, ``>``, ``>=`` and their conjunctions are accepted, and
    so are the sign flags of the unknowns (``Symbol('x', positive=True)``).
    The reduction is described in the module docstring; it raises
    ``NotImplementedError`` when it does not solve the system (within the
    time limit of the settings), ``TypeError`` for a statement which is
    not polynomial with rational coefficients in the unknowns (a
    parameter: :func:`linear_system_cases`), ``ValueError`` for a flag of
    an unknown which is no sign.

    Examples
    ========

    >>> from sympy_extras.core import Eq, symbols
    >>> from sympy_extras.solvers.diophantine_systems import diophantine_system
    >>> x, y, z = symbols('x y z')
    >>> diophantine_system([x**2 + y**2 - z**2, x + y - z + 4], [x, y, z])[:4]
    [IntegerFamily((-12, -5, -13)), IntegerFamily((-8, -6, -10)), IntegerFamily((-6, -8, -10)), IntegerFamily((-5, -12, -13))]
    >>> diophantine_system([x**2 + 2*x - y**2 - 3, x + y - 2*z], [x, y, z])
    []
    >>> diophantine_system([x - 2*y - 1, x**2 - 5*y**2 - 1], [x, y])
    [IntegerFamily((1, 0)), IntegerFamily((9, 4))]

    A half-line of a parameter is written with a nonnegative parameter
    ``s0``; the families of a Pell equation under an inequality are not
    resolved, and are returned as not exact:

    >>> diophantine_system([x - 3*y - 1, x > 0], [x, y])
    [IntegerFamily((3*s0 + 1, s0), (s0,))]
    >>> {f.exact for f in diophantine_system([x**2 - 2*y**2 - 1, x > 0], [x, y])}
    {False}
    """
    unknowns, stand_ins, eqs, rels = _prepared(_statements(equations), symbols)
    taken = {u.name for u in unknowns}
    found = _run(eqs, rels, stand_ins, taken)
    if found is None:
        raise NotImplementedError('the system %s is not solved' % (list(_statements(equations)),))
    return _deduplicated(_renamed(found, taken))


def integer_points(constraints: Union[Statement, Sequence[Statement]],
                   symbols: Optional[Sequence[Symbol]] = None) -> list[tuple[Integer, ...]]:
    """The integer points, sorted, of a bounded set given by polynomial
    equations and inequalities with rational coefficients (the
    coordinates in the order of ``symbols``). The bound of each
    coordinate is computed exactly (the projection of the real points by
    quantifier elimination); ``ValueError`` when the set of real points
    is not bounded, ``NotImplementedError`` when the projections are not
    computed within the time limit.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import integer_points
    >>> x, y = symbols('x y')
    >>> integer_points([x**2 + 3*y**2 <= 13, x*y >= 2], [x, y])
    [(-3, -1), (-2, -1), (-1, -2), (1, 2), (2, 1), (3, 1)]
    >>> integer_points([x**2 + y**2 < 1], [x, y]), integer_points([x**2 + y**2 < 0], [x, y])
    ([(0, 0)], [])
    """
    unknowns, stand_ins, eqs, rels = _prepared(_statements(constraints), symbols)
    solver = _Solver({u.name for u in unknowns})
    normal = solver._normalized(eqs, rels, stand_ins)
    if normal is None:
        return []
    try:
        found = solver._by_bounds(normal[0], normal[1], stand_ins, 0)
    except _GiveUp:
        found = None
    if found is None:
        formula = and_(*[eq(e, Integer(0)) for e in normal[0]], *[r.formula() for r in normal[1]])
        for x in stand_ins:
            projection = _real_projection(formula, x, [u for u in stand_ins if u != x])
            if projection is None:
                raise NotImplementedError('the projections of %s are not computed' % (constraints,))
            if _integer_ranges(projection) is None:
                raise ValueError('the set %s is not bounded' % (constraints,))
        raise NotImplementedError('the integer points of %s are not listed' % (constraints,))
    points: list[tuple[Integer, ...]] = []
    for f in found:
        point = f.point()
        if point is None:
            raise NotImplementedError('the integer points of %s are not listed' % (constraints,))
        points.append(tuple(Integer(v) for v in point))
    return sorted(set(points), key=lambda p: [v.p for v in p])


def solve_unsupported_equation(e: Expr, unknowns: Sequence[Symbol]) -> Optional[set[Solution]]:
    """The integer solutions of an equation ``e = 0`` of a type which
    :func:`~sympy_extras.solvers.diophantine.diophantine` has no solver
    for, by the reduction of :func:`diophantine_system` (a bounded set of
    real solutions, a product of polynomials equal to a constant): a set
    of tuples in the order of ``unknowns``, with integer parameters;
    ``None`` when it is not solved.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import solve_unsupported_equation
    >>> x, y, z = symbols('x y z', integer=True)
    >>> sorted(solve_unsupported_equation(x*y*z - 2, [x, y, z]))
    [(-2, -1, 1), (-2, 1, -1), (-1, -2, 1), (-1, -1, 2), (-1, 1, -2), (-1, 2, -1), (1, -2, -1), (1, -1, -2), (1, 1, 2), (1, 2, 1), (2, -1, -1), (2, 1, 1)]
    """
    stand_ins = [Dummy(u.name, integer=True) for u in unknowns]
    rule: dict[Basic, Basic] = {u: d for u, d in zip(unknowns, stand_ins)}
    replaced = _substituted(e, rule)
    if _polynomial_terms(replaced, stand_ins) is None:
        return None
    taken = {u.name for u in unknowns}
    found = _run([replaced], [], stand_ins, taken)
    if found is None or not all(f.exact for f in found):
        return None
    return {f.values for f in _renamed(found, taken)}


# ---------------------------------------------------------------------------
# linear systems with symbolic right-hand sides

def linear_system_cases(equations: Union[Statement, Sequence[Statement]], symbols: Sequence[Symbol],
                        integers: Sequence[Symbol] = ()) -> list[tuple[Boolean, list[IntegerFamily]]]:
    """The integer solutions of linear equations in the unknowns
    ``symbols`` with integer coefficients and right-hand sides which are
    any expressions in parameters: pairs ``(condition, families)``, the
    families being the solutions where the condition on the parameters
    holds (there is none where no condition holds). The conditions are
    those of the Hermite normal form of the matrix (see
    :func:`~sympy_extras.solvers.integers.linear_diophantine_system`):
    ``Contains(r/d, Integers)`` for a pivot ``d`` and ``Eq(r, 0)`` for a
    row without pivot, ``r`` a linear combination of the right-hand
    sides. When the coefficients of the unknowns are themselves symbolic
    the equation (only one) is split by the vanishing of the coefficients:
    an unknown ``x`` of coefficient ``a`` (an integer one first) is ``(c -
    b*y - ...)/a`` under ``Ne(a, 0)``, a family which is not ``exact``:
    its solutions are its points at which ``x`` is an integer (the greatest
    common divisor of symbolic coefficients has no closed form); the case
    ``Eq(a, 0)`` is solved again without ``x`` (which is then free). For
    ``a = 1`` or ``-1`` the family is exact when the right-hand side and
    the other coefficients are polynomials with integer coefficients in
    the parameters ``integers``, known to be integers (they could be
    anything else). ``TypeError`` for equations of another kind.

    Examples
    ========

    >>> from sympy_extras.core import Eq, symbols
    >>> from sympy_extras.solvers.diophantine_systems import linear_system_cases
    >>> x, y, z, a, b, c = symbols('x y z a b c')
    >>> linear_system_cases([Eq(6*x + 10*y, c)], [x, y])
    [(Contains(c/2, Integers), [IntegerFamily((c - 5*t0, -c/2 + 3*t0), (t0,))])]
    >>> linear_system_cases([x + y - a, x - y - b], [x, y])
    [(Contains(a, Integers) & Contains(-a/2 + b/2, Integers), [IntegerFamily((a/2 + b/2, a/2 - b/2))])]

    With a symbolic coefficient the family is not exact: its integer
    points are those where ``y`` is an integer.

    >>> linear_system_cases([a*x + 2*y - c], [x, y])
    [(True, [IntegerFamily((t0, -a*t0/2 + c/2), (t0,), exact=False)])]
    """
    statements = _statements(equations)
    rows: list[Expr] = []
    for s in statements:
        for e, op in _split_statement(s):
            if op != '==':
                raise TypeError('linear equations are expected, got %s' % (s,))
            rows.append(e)
    unknowns = list(symbols)
    taken = {u.name for u in unknowns}
    for e in rows:
        taken |= {s.name for s in e.free_symbols if isinstance(s, Symbol)}
    solver = _Solver(taken)
    matrix: list[list[Expr]] = []
    rhs: list[Expr] = []
    zero = tuple(0 for _ in unknowns)
    for e in rows:
        try:
            poly = Poly(e, *unknowns)
        except (BasePolynomialError, NotImplementedError, ValueError, TypeError):
            raise TypeError('%s is not linear in %s' % (e, unknowns))
        if poly.total_degree() > 1:
            raise TypeError('%s is not linear in %s' % (e, unknowns))
        coefficients = dict(poly.terms())
        matrix.append([coefficients.get(tuple(1 if j == i else 0 for j in range(len(unknowns))), Integer(0))
                       for i in range(len(unknowns))])
        rhs.append(expand(mul(Integer(-1), coefficients.get(zero, Integer(0)))))
    for i, row in enumerate(matrix):
        if all(isinstance(c, Rational) for c in row):
            # (rational coefficients: the equation times the lcm of their denominators)
            scale = lcm(*[c.as_fraction().denominator for c in row if isinstance(c, Rational)])
            matrix[i] = [expand(mul(Integer(scale), c)) for c in row]
            rhs[i] = expand(mul(Integer(scale), rhs[i]))
    if all(isinstance(c, Integer) for row in matrix for c in row):
        A = [[c.p for c in row if isinstance(c, Integer)] for row in matrix]
        parameters = [solver.parameter() for _ in unknowns]
        conditions, values, free = _hermite_solution(A, rhs, parameters)
        if false in conditions:
            return []
        family = IntegerFamily(values, parameters[:free])
        return [(and_(*conditions), _renamed([family], taken))]
    if len(rows) != 1:
        raise TypeError('symbolic coefficients of the unknowns are taken in one equation only')
    cases = _symbolic_cases(matrix[0], rhs[0], unknowns, solver, list(integers))
    return [(c, _renamed(f, taken)) for c, f in cases]


def _integer_valued(e: Expr, integers: Sequence[Symbol]) -> bool:
    """Whether ``e`` is a polynomial with integer coefficients in the
    symbols ``integers``, hence an integer."""
    if not e.free_symbols <= set(integers):
        return False
    terms = _polynomial_terms(e, integers)
    return terms is not None and all(v.denominator == 1 for v in terms.values())


def _symbolic_cases(coefficients: list[Expr], c: Expr, unknowns: Sequence[Symbol], solver: _Solver,
                    integers: list[Symbol]) -> list[tuple[Boolean, list[IntegerFamily]]]:
    """The cases of ``sum(a_i*x_i) = c`` by the vanishing of the symbolic
    coefficients (see :func:`linear_system_cases`)."""
    nonzero = [i for i, a in enumerate(coefficients) if a != 0]
    if not nonzero:
        condition = eq(c, Integer(0))
        if condition is false:
            return []
        parameters = [solver.parameter() for _ in unknowns]
        return [(condition, [IntegerFamily(parameters, parameters)])]
    # an integer coefficient first (1 or -1 best): it is not zero
    numeric = [i for i in nonzero if isinstance(coefficients[i], Integer)]
    units = [i for i in numeric if abs(as_expr(coefficients[i])) == 1]
    k = units[0] if units else (numeric[0] if numeric else nonzero[0])
    a = coefficients[k]
    others = [i for i in range(len(unknowns)) if i != k]
    chosen = {i: solver.parameter() for i in others}
    value = expand(mul(add(c, *[mul(Integer(-1), coefficients[i], chosen[i]) for i in others]), power(a, -1)))
    values = [value if i == k else chosen[i] for i in range(len(unknowns))]
    # (the value of x_k is an integer at some values of the parameters only, unless a = 1 or -1 and the others
    # are integers)
    exact = bool(units) and all(_integer_valued(e, integers) for e in [c] + [coefficients[i] for i in others])
    family = IntegerFamily(values, [chosen[i] for i in others], exact)
    cases: list[tuple[Boolean, list[IntegerFamily]]] = [(ne(a, Integer(0)), [family])]
    zero = eq(a, Integer(0))
    if not isinstance(a, Integer) and zero is not false:
        # the case a = 0: a symbol is replaced by 0 in the other coefficients
        rule: dict[Basic, Basic] = {a: Integer(0)} if isinstance(a, Symbol) else {}
        rest = [Integer(0) if i == k else _substituted(coefficients[i], rule) for i in range(len(unknowns))]
        for condition, families in _symbolic_cases(rest, _substituted(c, rule), unknowns, solver, integers):
            both = and_(zero, condition)
            if both is not false:
                cases.append((both, families))
    return cases


# ---------------------------------------------------------------------------
# the sets of solve

def _image(family: IntegerFamily) -> Set:
    """The points of a family: a point, or the image of the integers (of
    the nonnegative integers for a nonnegative parameter)."""
    if not family.parameters:
        return point_set(Tuple(*family.values))
    bases: list[Set] = [Naturals0 if p.is_nonnegative is True else Integers for p in family.parameters]
    if family.values == family.parameters and len(bases) > 1:
        return product_set(*bases)
    return image_set(Tuple(*family.parameters), Tuple(*family.values), *bases)


def families_as_set(families: Sequence[IntegerFamily], symbols: Sequence[Symbol], condition: Boolean) -> Set:
    """The union of the points of the families: the points as a finite
    set, the families as images of the integers (of the nonnegative
    integers for a nonnegative parameter), those which are not exact under
    ``condition`` (one ``ConditionSet`` of the unknowns ``symbols``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import IntegerFamily, families_as_set
    >>> x, y = symbols('x y')
    >>> t = symbols('t', integer=True)
    >>> families_as_set([IntegerFamily((1, 2)), IntegerFamily((t, 2*t), (t,), False)], [x, y], x > 0)
    Union(ConditionSet((x, y), x > 0, ImageSet(Lambda(t, (t, 2*t)), Integers)), {(1, 2)})
    """
    points = [Tuple(*f.values) for f in families if f.is_point and f.exact]
    parts: list[Set] = [point_set(*points)] if points else []
    parts.extend(_image(f) for f in families if f.exact and not f.is_point)
    inexact = [_image(f) for f in families if not f.exact]
    if inexact:
        parts.append(condition_set(Tuple(*symbols), condition, union(*inexact)))
    return union(*parts) if parts else EmptySet


def integer_solution_set(statements: Union[Statement, Sequence[Statement]], symbols: Sequence[Symbol]) -> Set:
    """The integer solutions of :func:`diophantine_system` as a set of the
    core (:func:`families_as_set`), the families which are not exact
    under the condition of the statements and of the sign flags of the
    unknowns. The unknowns are integers; ``NotImplementedError`` when the
    system is not solved.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import integer_solution_set
    >>> x, y = symbols('x y')
    >>> integer_solution_set([x*y - 2, x + y > 0], [x, y])
    {(1, 2), (2, 1)}
    >>> integer_solution_set([y - x**2, y < 5], [x, y])
    {(-2, 4), (-1, 1), (0, 0), (1, 1), (2, 4)}
    >>> integer_solution_set([x - 3*y - 1, x > 0], [x, y])
    ImageSet(Lambda(s0, (3*s0 + 1, s0)), Naturals0)
    """
    items = _statements(statements)
    families = diophantine_system(items, symbols)
    return families_as_set(families, symbols, statements_condition(items, symbols))


def statements_condition(statements: Sequence[Statement], symbols: Sequence[Symbol]) -> Boolean:
    """The inequalities of the statements and the sign flags of the
    unknowns as one conjunction, the condition of the families which are
    not exact (they satisfy the equations).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine_systems import statements_condition
    >>> x, y = symbols('x y')
    >>> statements_condition([x**2 - 2*y**2 - 1, x > 0], [x, y])
    x > 0
    """
    relations: list[Boolean] = []
    for s in statements:
        for e, op in _split_statement(s):
            if op != '==':
                relations.append(_relation(op, e))
    for u in symbols:
        relations.extend(_relation(op, u) for op in (_flag_relations(u) or []))
    return and_(*relations)
