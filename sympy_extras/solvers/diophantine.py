r"""Polynomial Diophantine equations: the integer solutions of ``f = 0``.

The solver is a port of SymPy's ``sympy/solvers/diophantine/diophantine.py``
(SymPy 1.14), typed and running on :mod:`sympy_extras.core`, extended
where SymPy gives up or answers wrongly. :func:`diophantine` factors the
polynomial, solves each factor according to its type
(:func:`classify_diop`) and merges the solutions:

* ``linear``: ``a1*x1 + ... + an*xn = c``, the general solution in the
  parameters ``t_0, t_1, ...`` (SymPy's reduction to equations in two
  unknowns);
* ``univariate``: the integer roots;
* ``binary_quadratic``: ``A*x**2 + B*x*y + C*y**2 + D*x + E*y + F = 0``,
  all of its solutions: the hyperbolic and parabolic cases, a square
  discriminant by the factorisation ``U*V = N`` of the form (finitely
  many divisors, or the two lines when ``N = 0``), and otherwise the
  reduction to ``X**2 - D*Y**2 = N`` (Lagrange, Matthews' and Robertson's
  algorithms: :func:`diop_DN`, :func:`cornacchia`, :func:`PQa`), whose
  solutions are finitely many for ``D < 0`` and families
  ``((r + s*sqrt(D))*(T + U*sqrt(D))**t + ...)/2`` for ``D > 0``;
* ``homogeneous_ternary_quadratic`` (and its ``normal`` form):
  ``Q(x, y, z) = 0``, *every* solution, as the union of the families
  ``k*(X(p, q), Y(p, q), Z(p, q))`` of
  :func:`~sympy_extras.solvers.conics.cone_families` over all the integers
  ``k, p, q`` (SymPy returns one family, which misses solutions: ``(3, 4,
  5)`` of ``x**2 + y**2 = z**2``); a form of determinant 0 (irreducible,
  so anisotropic on a plane) has the multiples of its kernel only;
* ``general_pythagorean``: ``a1**2*x1**2 + ... = an**2*xn**2``: in four
  unknowns the complete families of the quaternary cones of
  :mod:`~sympy_extras.solvers.diophantine_quadratic`; in five or more
  ``NotImplementedError`` (SymPy's family, still given by
  :func:`diop_general_pythagorean`, covers every solution up to a
  rational factor only: ``(1, 2, 2, 3)`` is not one of its values);
* ``general_sum_of_squares`` and ``general_sum_of_even_powers``: the
  representations of ``k`` by nonnegative values in increasing order, the
  others by ``permute=True`` (with the zeros, which SymPy forgets for the
  even powers: ``x**4 + y**4 = 16``);
* ``cubic_thue`` and ``binary_form`` (new): ``F(x, y) = m`` for a binary
  form of degree ``n >= 3``, solved by
  :func:`~sympy_extras.solvers.thue_equation.thue` on an irreducible
  factor of degree at least 3, by a linear factor ``G = d`` (``d`` a
  divisor of ``m``) and the integer roots of ``F - m`` on that line, or by
  a definite quadratic factor; SymPy raises ``NotImplementedError``.

The inhomogeneous ternary and general quadratics, and the equations of
degree 3 or more in more than two unknowns (or not a form plus a constant
in two), raise ``NotImplementedError``, as in SymPy.

Behaviour decisions (also in ``docs/conventions.md``):

* the solutions are a ``set`` of tuples in the order of the unknowns
  sorted by :func:`~sympy_extras.core.sorting.default_sort_key`, or of
  ``syms`` (all of them: SymPy put a reordering by a cycle of three
  unknowns in the wrong places);
* the parameters are integers named as in SymPy (``t``, ``t_0, t_1,
  ...``, ``n1, n2, ...`` for the unknowns missing from a factor) and
  ``k, p, q`` for the cones; a name already taken by an unknown (of the
  whole equation, not only of the factor) gets an underscore appended;
* ``permute=True`` applies the changes of sign under which the
  polynomial is invariant (computed from its monomials: SymPy guessed them
  from the coefficients and permuted the sign of ``x`` in ``x**2 + y**2 +
  x - 6``, so that ``(-2, 0)`` came out), and, for the sums of squares and
  of even powers, every signed permutation; both for each factor (on its
  own unknowns) and for the whole polynomial (SymPy looked at the
  unfactored polynomial only: ``(x**4 + y**4 - 17)**2`` lost ``(2, 1)``);
* the assumptions on the unknowns (positive, odd, ...) remove the points
  which contradict them, also the images of ``permute``; a sum of like
  powers is represented by an image of its sorted representative which
  keeps them (``x`` odd in ``x**4 + y**4 = 97``: ``(3, 2)``, where SymPy
  found nothing); a family is removed only when one of its values
  contradicts them for every value of the parameters (its sign), and is
  otherwise kept whole: it may have instances which do not satisfy them
  (the families of a cone have a free sign: ``d < 0`` in ``a**2 + b**2 +
  c**2 = d**2`` keeps them);
* an equation without unknowns (``x - x``, an unevaluated ``Eq(x, x)``)
  has the empty set, as in SymPy; a Boolean (``eq(x, x)``, which is
  ``True``) or an inequality raises ``TypeError``;
* :func:`diop_solve` and the solvers of a type always return a set of
  tuples (SymPy returns a tuple for some types and a set for others);
* :func:`PQa` gives the partial quotients of ``(P + sqrt(D))/Q`` also for
  ``Q < 0`` (SymPy's are wrong when ``Q`` divides ``P + isqrt(D)``), while
  :func:`diop_DN` keeps SymPy's recurrence, and so SymPy's fundamental
  solutions (the other choice gives the negatives of some of them);
  :func:`transformation_to_DN` raises ``ValueError`` for a parabola with a
  linear term, which has no form ``X**2 - D*Y**2 = N``;
* a denominator: the solutions of the numerator at which it is zero are
  dropped; the families are kept when it is not zero on all of them
  (values of the parameters where it vanishes are not excluded).

Examples
========

>>> from sympy_extras.core import symbols
>>> from sympy_extras.solvers.diophantine import diophantine
>>> x, y, z = symbols('x y z', integer=True)
>>> diophantine(3*x + 5*y - 7)
{(5*t_0 + 14, -3*t_0 - 7)}
>>> sorted(diophantine(x**2 - 3*x*y + 2*y**2 - x + 5))
[(-19, -11), (-13, -11), (5, 5), (11, 5)]
>>> sorted(diophantine(x**2 + y**2 - 25, permute=True))[:4]
[(-5, 0), (-4, -3), (-4, 3), (-3, -4)]
>>> sorted(diophantine(x**3 - 2*y**3 - 1))
[(-1, -1), (1, 0)]

References
==========

.. [1] SymPy Development Team, ``sympy/solvers/diophantine/diophantine.py``
       (SymPy 1.14) and the references of its docstrings.
.. [2] J. P. Robertson, *Solving the generalized Pell equation x**2 -
       D*y**2 = N*, 2004.
.. [3] K. Matthews, *Solving the Diophantine equation ax**2 + bxy + cy**2 +
       dx + ey + f = 0*, 2000.
.. [4] D. E. Knuth, *The Art of Computer Programming*, vol. 2, 4.5.3
       (continued fractions); G. Cornacchia, *Su di un metodo per la
       risoluzione in numeri interi dell'equazione ...*, 1908.
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py (SymPy 1.14.0)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: strict typing, equations analysed into integer coefficient
# dictionaries, sets of tuples everywhere, complete cone families,
# a square discriminant by U*V = N, binary forms by Thue, fixed permute.
# ---------------------------------------------------------------------
from __future__ import annotations

from fractions import Fraction
from itertools import permutations, product
from math import gcd, isqrt, lcm
from typing import Final, Iterator, Optional, Sequence, Union

from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.core.exprtools import factor_terms
from sympy_extras.core.function import expand
from sympy_extras.core.intfunc import igcdex, integer_nthroot
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import pow as power, sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.sorting import default_sort_key
from sympy_extras.core.symbol import Symbol
from sympy_extras.ntheory.factor_ import divisors, factorint, perfect_power
from sympy_extras.ntheory.primetest import is_square, isprime, jacobi_symbol
from sympy_extras.ntheory.generate import nextprime
from sympy_extras.ntheory.residue_ntheory import sqrt_mod_all
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, factor_list
from sympy_extras.solvers.conics import TernaryForm, cone_families

__all__ = ['DiophantineEquation', 'diophantine', 'diop_solve', 'classify_diop', 'diop_linear', 'diop_quadratic',
           'diop_DN', 'diop_bf_DN', 'cornacchia', 'PQa', 'transformation_to_DN', 'find_DN', 'diop_ternary_quadratic',
           'diop_general_pythagorean', 'diop_general_sum_of_squares', 'diop_general_sum_of_even_powers',
           'base_solution_linear', 'prime_as_sum_of_two_squares', 'sum_of_three_squares', 'sum_of_four_squares',
           'power_representation', 'sum_of_squares', 'partition', 'square_factor', 'permute_signs',
           'signed_permutations', 'diop_known']

#: the exponents of the unknowns in a monomial
Exponents = tuple[int, ...]
#: one value for each unknown
Solution = tuple[Expr, ...]
_Vector = tuple[Fraction, Fraction]
_Matrix = tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]

LINEAR: Final = 'linear'
UNIVARIATE: Final = 'univariate'
BINARY_QUADRATIC: Final = 'binary_quadratic'
INHOMOGENEOUS_TERNARY_QUADRATIC: Final = 'inhomogeneous_ternary_quadratic'
HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL: Final = 'homogeneous_ternary_quadratic_normal'
HOMOGENEOUS_TERNARY_QUADRATIC: Final = 'homogeneous_ternary_quadratic'
INHOMOGENEOUS_GENERAL_QUADRATIC: Final = 'inhomogeneous_general_quadratic'
HOMOGENEOUS_GENERAL_QUADRATIC: Final = 'homogeneous_general_quadratic'
GENERAL_SUM_OF_SQUARES: Final = 'general_sum_of_squares'
GENERAL_PYTHAGOREAN: Final = 'general_pythagorean'
CUBIC_THUE: Final = 'cubic_thue'
GENERAL_SUM_OF_EVEN_POWERS: Final = 'general_sum_of_even_powers'
BINARY_FORM: Final = 'binary_form'

#: the types which are recognised (not all of them solved)
diop_known: Final = frozenset({LINEAR, UNIVARIATE, BINARY_QUADRATIC, INHOMOGENEOUS_TERNARY_QUADRATIC,
                               HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL, HOMOGENEOUS_TERNARY_QUADRATIC,
                               INHOMOGENEOUS_GENERAL_QUADRATIC, HOMOGENEOUS_GENERAL_QUADRATIC,
                               GENERAL_SUM_OF_SQUARES, GENERAL_PYTHAGOREAN, CUBIC_THUE,
                               GENERAL_SUM_OF_EVEN_POWERS, BINARY_FORM})

ZERO: Final = Integer(0)
ONE: Final = Integer(1)


def _parameter(name: str, avoid: Sequence[Symbol] = ()) -> Symbol:
    """An integer parameter named ``name``, with underscores appended
    while an unknown of the equation has the name."""
    taken = {s.name for s in avoid}
    while name in taken:
        name += '_'
    return Symbol(name, integer=True)


def _sign(a: int) -> int:
    return (a > 0) - (a < 0)


# ---------------------------------------------------------------------------
# the equation

class DiophantineEquation:
    """A polynomial equation ``f = 0`` with integer coefficients analysed
    for its type: the unknowns (sorted, or as given), the coefficients by
    the exponents of the monomials, the total degree and the type
    (``kind``, one of :data:`diop_known`, or ``None``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import DiophantineEquation
    >>> x, y = symbols('x y')
    >>> e = DiophantineEquation(x**2 - 3*x*y + 5)
    >>> e.kind, e.coefficients, e.total_degree
    ('binary_quadratic', {(2, 0): 1, (1, 1): -3, (0, 0): 5}, 2)
    """

    def __init__(self, equation: ExprLike, symbols: Optional[Sequence[Symbol]] = None) -> None:
        expr = expand(to_expr(equation))
        unknowns = list(symbols) if symbols is not None else sorted(expr.free_symbols, key=default_sort_key)
        if not unknowns:
            raise ValueError('equation should have 1 or more free symbols')
        try:
            poly = Poly(expr, *unknowns)
        except BasePolynomialError:
            raise TypeError('Equation should be a polynomial with Rational coefficients.')
        coefficients: dict[Exponents, int] = {}
        for monomial, c in poly.terms():
            if not isinstance(c, Integer):
                raise TypeError('Coefficients should be Integers')
            coefficients[tuple(monomial)] = c.p
        self.equation: Final[Expr] = expr
        self.symbols: Final[tuple[Symbol, ...]] = tuple(unknowns)
        self.coefficients: Final[dict[Exponents, int]] = coefficients
        self.dimension: Final[int] = len(unknowns)
        self.total_degree: Final[int] = max((sum(m) for m in coefficients), default=0)
        #: no constant term
        self.homogeneous: Final[bool] = self._unit(-1) not in coefficients
        #: no term of degree 1
        self.homogeneous_order: Final[bool] = not any(sum(m) == 1 for m in coefficients)
        self.kind: Final[Optional[str]] = self._kind()

    def _unit(self, i: int, e: int = 1) -> Exponents:
        """The exponents of ``symbols[i]**e`` (of 1 for ``i = -1``)."""
        return tuple(e if j == i else 0 for j in range(len(self.symbols)))

    def coeff(self, *exponents: int) -> int:
        """The coefficient of the monomial with these exponents."""
        return self.coefficients.get(tuple(exponents), 0)

    def linear(self, i: int) -> int:
        """The coefficient of ``symbols[i]``."""
        return self.coefficients.get(self._unit(i), 0)

    def square(self, i: int) -> int:
        """The coefficient of ``symbols[i]**2``."""
        return self.coefficients.get(self._unit(i, 2), 0)

    def product(self, i: int, j: int) -> int:
        """The coefficient of ``symbols[i]*symbols[j]``, ``i != j``."""
        return self.coefficients.get(tuple(1 if k in (i, j) else 0 for k in range(len(self.symbols))), 0)

    @property
    def constant(self) -> int:
        """The constant term."""
        return self.coefficients.get(self._unit(-1), 0)

    def _kind(self) -> Optional[str]:
        # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:classify_diop (the matches methods)
        d, n = self.total_degree, self.dimension
        nonconstant = [m for m in self.coefficients if sum(m)]
        cross = any(sum(1 for e in m if e) > 1 for m in nonconstant)
        if d == 1:
            return LINEAR
        if n == 1:
            return UNIVARIATE
        if d == 2 and n == 2:
            return BINARY_QUADRATIC
        if d == 2 and n == 3 and self.homogeneous:
            if not self.homogeneous_order:
                return INHOMOGENEOUS_TERNARY_QUADRATIC
            squares = all(max(m) == 2 for m in nonconstant)
            if len(nonconstant) == 3 and squares:
                return HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL
            return HOMOGENEOUS_TERNARY_QUADRATIC
        if d == 2 and n >= 3:
            if not self.homogeneous_order or (cross and not self.homogeneous):
                return INHOMOGENEOUS_GENERAL_QUADRATIC
            if cross:
                return HOMOGENEOUS_GENERAL_QUADRATIC
            if all(self.coefficients[m] == 1 for m in nonconstant):
                return GENERAL_SUM_OF_SQUARES
            values = list(self.coefficients.values())
            if all(is_square(abs(c)) for c in values) and abs(sum(_sign(c) for c in values)) == n - 2:
                return GENERAL_PYTHAGOREAN
            return None
        if d == 3 and n == 2:
            return CUBIC_THUE
        if d > 3 and d % 2 == 0 and all(max(m) == d and self.coefficients[m] == 1 for m in nonconstant):
            return GENERAL_SUM_OF_EVEN_POWERS
        if n == 2 and d > 3 and all(sum(m) == d for m in nonconstant):
            return BINARY_FORM
        return None


def classify_diop(eq: ExprLike) -> tuple[list[Symbol], dict[Expr, int], str]:
    """The unknowns, the coefficients (by monomial, ``1`` for the
    constant) and the type of ``eq = 0``; ``NotImplementedError`` for an
    equation of no known type.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import classify_diop
    >>> x, y, z = symbols('x y z')
    >>> classify_diop(4*x + 6*y - 4)
    ([x, y], {1: -4, x: 4, y: 6}, 'linear')
    >>> print(classify_diop(x**2 + y**2 - x*y + x + 5)[2], classify_diop(x**4 - 5*x**2*y**2 + y**4 - 7)[2])
    binary_quadratic binary_form
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:classify_diop
    equation = DiophantineEquation(eq)
    if equation.kind is None:
        raise NotImplementedError('This equation is not yet recognized or else has not been simplified '
                                  'sufficiently to put it in a form recognized by diop_classify().')
    coefficients: dict[Expr, int] = {}
    for m, c in sorted(equation.coefficients.items(), key=lambda mc: (sum(mc[0]), [-e for e in mc[0]])):
        coefficients[mul(*[power(s, e) for s, e in zip(equation.symbols, m) if e])] = c
    return list(equation.symbols), coefficients, equation.kind


# ---------------------------------------------------------------------------
# small helpers

def _remove_gcd(*x: int) -> tuple[int, ...]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_remove_gcd
    g = 0
    for i in x:
        g = gcd(g, i)
    if g in (0, 1):
        return tuple(x)
    return tuple(i//g for i in x)


def _rational_pq(a: int, b: int) -> tuple[int, int]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_rational_pq
    p, q = _remove_gcd(_sign(b)*a, abs(b))
    return p, q


def square_factor(a: int) -> int:
    """The largest ``f`` with ``f**2`` dividing ``a`` (``a != 0``).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import square_factor
    >>> square_factor(24), square_factor(-36), square_factor(1)
    (2, 6, 1)
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:square_factor
    f = 1
    for p, e in factorint(abs(a)).items():
        f *= p**(e//2)
    return f


def _symmetric_residue(a: int, m: int) -> int:
    """The residue of ``a`` modulo ``m`` in ``(-m/2, m/2]``."""
    a %= m
    return a if a <= m//2 else a - m


def _canonical_signs(solution: Solution) -> Solution:
    """No ``-s`` for a parameter ``s`` unless ``s`` is also a value
    (``(-t, 3*t)`` is written ``(t, -3*t)``)."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:DiophantineSolutionSet.add
    values = list(solution)
    for i in range(len(values)):
        negated = -values[i]
        if isinstance(negated, Symbol) and negated not in values:
            values = [to_expr(v.subs(negated, -negated)) for v in values]
    return tuple(values)


def _expr(n: Union[int, Fraction]) -> Expr:
    if isinstance(n, Fraction):
        return Rational(n.numerator, n.denominator)
    return Integer(n)


# ---------------------------------------------------------------------------
# linear equations

def base_solution_linear(c: int, a: int, b: int, t: Optional[Symbol] = None) -> Optional[tuple[Expr, Expr]]:
    """The general solution ``(x, y)`` of ``a*x + b*y = c`` in the
    parameter ``t`` (a particular solution without it), or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Symbol
    >>> from sympy_extras.solvers.diophantine import base_solution_linear
    >>> base_solution_linear(5, 2, 3), base_solution_linear(5, 2, 3, Symbol('t'))
    ((-5, 5), (3*t - 5, 5 - 2*t))
    >>> base_solution_linear(3, 2, 4) is None
    True
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:base_solution_linear
    base = _base_solution(c, a, b)
    if base is None:
        return None
    x0, y0, hx, hy = base
    if t is None:
        return Integer(x0), Integer(y0)
    return add(Integer(x0), mul(Integer(hx), t)), add(Integer(y0), mul(Integer(hy), t))


def _base_solution(c: int, a: int, b: int) -> Optional[tuple[int, int, int, int]]:
    """``(x0, y0, hx, hy)`` with the solutions ``(x0 + hx*t, y0 + hy*t)``
    of ``a*x + b*y = c``, as SymPy writes them, or ``None``."""
    a, b, c = _remove_gcd(a, b, c)
    if c == 0:
        x0 = y0 = 0
    else:
        x0, y0, d = igcdex(abs(a), abs(b))
        x0 *= _sign(a)
        y0 *= _sign(b)
        if c % d:
            return None
        x0, y0 = c*x0, c*y0
    s = -1 if b < 0 else 1
    return x0, y0, b*s, -a*s


class _Combination:
    """An integer linear combination ``constant + sum c_i*params[i]``."""

    def __init__(self, constant: int = 0, coefficients: Optional[dict[int, int]] = None) -> None:
        self.constant: Final[int] = constant
        self.coefficients: Final[dict[int, int]] = {i: c for i, c in (coefficients or {}).items() if c}

    def __add__(self, other: _Combination) -> _Combination:
        coefficients = dict(self.coefficients)
        for i, c in other.coefficients.items():
            coefficients[i] = coefficients.get(i, 0) + c
        return _Combination(self.constant + other.constant, coefficients)

    def terms(self) -> list[tuple[int, Optional[int]]]:
        """``(coefficient, index)`` of the terms as SymPy's ``Add.make_args``
        lists them: the constant (``index`` ``None``) unless it is ``0``
        and there are parameters, then the parameters."""
        terms: list[tuple[int, Optional[int]]] = []
        if self.constant or not self.coefficients:
            terms.append((self.constant, None))
        terms.extend((c, i) for i, c in sorted(self.coefficients.items()))
        return terms

    def expr(self, params: Sequence[Symbol]) -> Expr:
        return add(Integer(self.constant), *[mul(Integer(c), params[i]) for i, c in sorted(self.coefficients.items())])


def _linear_solution(a: Sequence[int], c: int, params: Sequence[Symbol]) -> Optional[list[Expr]]:
    """The general solution of ``a[0]*x0 + ... + a[n-1]*x[n-1] = c`` in
    the parameters, or ``None``."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:Linear.solve
    A = list(a)
    if len(A) == 1:
        q, r = divmod(c, A[0])
        return None if r else [Integer(q)]
    B: list[int] = []
    if len(A) > 2:
        B.append(gcd(A[-2], A[-1]))
        A[-2] //= B[0]
        A[-1] //= B[0]
        for i in range(len(A) - 3, 0, -1):
            g = gcd(B[0], A[i])
            B[0] //= g
            A[i] //= g
            B.insert(0, g)
    B.append(A[-1])
    solutions: list[_Combination] = []
    rest = _Combination(c)
    for Ai, Bi in zip(A, B):
        tot_x, tot_y = _Combination(), _Combination()
        for k, j in rest.terms():
            pnew = 0 if j is None else j + 1
            base = _base_solution(k, Ai, Bi)
            if base is None:
                return None
            x0, y0, hx, hy = base
            if j is None:
                tot_x = tot_x + _Combination(x0, {pnew: hx})
                tot_y = tot_y + _Combination(y0, {pnew: hy})
            else:
                tot_x = tot_x + _Combination(0, {j: x0, pnew: hx})
                tot_y = tot_y + _Combination(0, {j: y0, pnew: hy})
        solutions.append(tot_x)
        rest = tot_y
    solutions.append(rest)
    return [s.expr(params) for s in solutions]


def _linear_parameters(param: Symbol, count: int, avoid: Sequence[Symbol]) -> list[Symbol]:
    return [_parameter('%s_%d' % (param.name, i), avoid) for i in range(count)]


def _solve_linear(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    params = _linear_parameters(param, eq.dimension, eq.symbols)
    values = _linear_solution([eq.linear(i) for i in range(eq.dimension)], -eq.constant, params)
    return set() if values is None else {_canonical_signs(tuple(values))}


def diop_linear(eq: ExprLike, param: Optional[Symbol] = None) -> Optional[Solution]:
    """The general solution of a linear Diophantine equation in the
    parameters ``t_0, t_1, ...`` (from ``param``), or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_linear
    >>> x, y, z = symbols('x y z')
    >>> diop_linear(2*x - 3*y - 5)
    (3*t_0 - 5, 2*t_0 - 5)
    >>> diop_linear(2*x + 4*y - 3) is None
    True
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_linear
    equation = DiophantineEquation(eq)
    if equation.kind != LINEAR:
        raise ValueError('not a linear equation: %s' % (eq,))
    solutions = _solve_linear(equation, param if param is not None else Symbol('t', integer=True))
    return next(iter(solutions)) if solutions else None


# ---------------------------------------------------------------------------
# univariate equations

def _integer_roots(expr: Expr, x: Symbol) -> list[int]:
    """The integer roots of a polynomial in ``x`` with integer
    coefficients, from its linear factors."""
    roots: list[int] = []
    for factor, _ in factor_list(expr, x)[1]:
        coeffs = Poly(factor, x).all_coeffs()
        if len(coeffs) == 2:
            a, b = coeffs
            if isinstance(a, Integer) and isinstance(b, Integer) and b.p % a.p == 0:
                roots.append(-b.p//a.p)
    return sorted(roots)


def _solve_univariate(eq: DiophantineEquation) -> set[Solution]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:Univariate.solve
    return {(Integer(r),) for r in _integer_roots(eq.equation, eq.symbols[0])}


# ---------------------------------------------------------------------------
# the generalised Pell equation x**2 - D*y**2 = N

def PQa(P_0: int, Q_0: int, D: int) -> Iterator[tuple[int, int, int, int, int, int]]:
    """The continued fraction of ``(P_0 + sqrt(D))/Q_0``: the tuples
    ``(P_i, Q_i, a_i, A_i, B_i, G_i)`` of the PQa algorithm (an infinite
    generator); ``Q_0`` must divide ``D - P_0**2``.

    The partial quotient ``a_i`` is the floor of ``(P_i + sqrt(D))/Q_i``
    also for a negative ``Q_i`` (SymPy takes that of ``(P_i +
    isqrt(D))/Q_i``, which is one more when ``Q_i < 0`` divides ``P_i +
    isqrt(D)``: ``PQa(3, 7, 2)`` gave the quotients ``0, 2, -2, ...``
    instead of ``0, 1, 1, 1, 2, 2, ...``, sympy/sympy#32025 BQ4).

    Examples
    ========

    >>> from itertools import islice
    >>> from sympy_extras.solvers.diophantine import PQa
    >>> list(islice(PQa(13, 4, 5), 4))
    [(13, 4, 3, 3, 1, -1), (-1, 1, 1, 4, 1, 3), (2, 1, 4, 19, 5, 11), (2, 1, 4, 80, 21, 47)]
    >>> [a for _, _, a, _, _, _ in islice(PQa(3, 7, 2), 6)]
    [0, 1, 1, 1, 2, 2]
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:PQa
    return _pqa(P_0, Q_0, D, True)


def _pqa(P_0: int, Q_0: int, D: int, exact: bool) -> Iterator[tuple[int, int, int, int, int, int]]:
    """:func:`PQa`; with ``exact`` false the partial quotients are SymPy's
    ``(P_i + isqrt(D))//Q_i``, which :func:`_diop_DN` keeps so that its
    fundamental solutions are SymPy's (the identity ``G_i**2 - D*B_i**2 =
    (-1)**(i+1)*Q_(i+1)*Q_0`` holds for any integer quotients, and the
    norms are checked there)."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:PQa
    sqD = isqrt(D)
    # sqrt(D) is irrational unless D is a square: then the floor of (P + sqrt(D))/Q for Q < 0 is
    # floor((-P - sqrt(D))/|Q|) = floor((-P - isqrt(D) - 1)/|Q|)
    irrational = exact and sqD*sqD != D
    A2 = B1 = 0
    A1 = B2 = 1
    G1 = Q_0
    G2 = -P_0
    P_i = P_0
    Q_i = Q_0
    while True:
        a_i = (-P_i - sqD - 1)//(-Q_i) if irrational and Q_i < 0 else (P_i + sqD)//Q_i
        A1, A2 = a_i*A1 + A2, A1
        B1, B2 = a_i*B1 + B2, B1
        G1, G2 = a_i*G1 + G2, G1
        yield P_i, Q_i, a_i, A1, B1, G1
        P_i = a_i*Q_i - P_i
        Q_i = (D - P_i**2)//Q_i


def _continued_fraction_length(p: int, q: int, d: int) -> int:
    """The number of terms of the continued fraction of ``(p +
    sqrt(d))/q``, ``d`` not a square: those before the period and one
    period (``len`` of SymPy's ``continued_fraction_periodic`` with the
    period counted term by term)."""
    s = 1
    if q < 0:
        p, q, s = -p, -q, -1
    if (d - p*p) % q:
        d *= q*q
        p *= q
        q *= q
    root = isqrt(d)
    seen: set[tuple[int, int]] = set()
    count = 0
    while (p, q) not in seen:
        seen.add((p, q))
        count += 1
        # the floor of (p + s*sqrt(d))/q for q > 0 and d not a square
        a = (p + root)//q if s > 0 else (p - root - 1)//q
        p = a*q - p
        q = (d - p*p)//q
    return count


def _special_diop_DN(D: int, N: int) -> list[tuple[int, int]]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_special_diop_DN
    sqrt_D = isqrt(D)
    F = {N//f**2: f for f in divisors(square_factor(abs(N)))}
    P = 0
    Q = 1
    G0, G1 = 0, 1
    B0, B1 = 1, 0
    solutions: list[tuple[int, int]] = []
    while True:
        for _ in range(2):
            a = (P + sqrt_D)//Q
            P = a*Q - P
            Q = (D - P**2)//Q
            G0, G1 = G1, a*G1 + G0
            B0, B1 = B1, a*B1 + B0
            s = G1**2 - D*B1**2
            if s in F:
                f = F[s]
                solutions.append((f*G1, f*B1))
        if Q == 1:
            break
    return solutions


def _diop_DN(D: int, N: int) -> list[tuple[int, int]]:
    """The fundamental solutions of ``x**2 - D*y**2 = N`` (all of them for
    ``D < 0`` or ``D`` a positive square), except for the equations with
    infinitely many solutions not given by Pell's equation (``D = 0`` or
    ``D`` a square with ``N = 0``)."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN
    if D < 0:
        if N == 0:
            return [(0, 0)]
        if N < 0:
            return []
        sol: list[tuple[int, int]] = []
        for d in divisors(square_factor(N)):
            for x, y in sorted(cornacchia(1, -D, N//d**2)):
                sol.append((d*x, d*y))
                if D == -1:
                    sol.append((d*y, d*x))
        return sol
    if D == 0:
        raise ValueError('x**2 = N has its own solutions')
    sD, exact = integer_nthroot(D, 2)
    if exact:
        if N == 0:
            raise ValueError('a square D and N = 0 have infinitely many solutions')
        sol = []
        # (x - sD*y)*(x + sD*y) = N: the factors differ by 2*sD*y and their product is N, so 2*sD*y <= |N| - 1
        # for N > 0 and <= |N| + 1 for N < 0 (the solutions with N < 0 were lost, sympy/sympy#32025 BQ3)
        for y in range((abs(N) - _sign(N))//(2*sD) + 1):
            value = D*y**2 + N
            if value >= 0:
                sq, ok = integer_nthroot(value, 2)
                if ok:
                    sol.append((sq, y))
        return sol
    # task DA: a large D walks the period of sqrt(D) once (ntheory/quadratic_forms.py)
    if D > 10**6 and N != 0:
        from sympy_extras.ntheory.quadratic_forms import pell_fundamental_solutions
        return pell_fundamental_solutions(D, N)
    if 1 < N**2 < D:
        return _special_diop_DN(D, N)
    if N == 0:
        return [(0, 0)]
    sol = []
    if abs(N) == 1:
        pqa = _pqa(0, 1, D, False)
        _, _, _, _, prev_B, prev_G = next(pqa)
        j = 0
        for j, (_, _, a, _, _B, _G) in enumerate(pqa):
            if a == 2*sD:
                break
            prev_B, prev_G = _B, _G
        if j % 2:
            if N == 1:
                sol.append((prev_G, prev_B))
            return sol
        if N == -1:
            return [(prev_G, prev_B)]
        for _ in range(j):
            _, _, _, _, _B, _G = next(pqa)
        return [(_G, _B)]
    for f in divisors(square_factor(N)):
        m = N//f**2
        am = abs(m)
        for sqm in sqrt_mod_all(D, am):
            z = _symmetric_residue(sqm, am)
            pqa = _pqa(z, am, D, False)
            _, _, _, _, prev_B, prev_G = next(pqa)
            for _ in range(_continued_fraction_length(z, am, D) - 1):
                _, q, _, _, _B, _G = next(pqa)
                if abs(q) == 1:
                    if prev_G**2 - D*prev_B**2 == m:
                        sol.append((f*prev_G, f*prev_B))
                    else:
                        minus = _diop_DN(D, -1)
                        if minus:
                            sol.append((f*(prev_G*minus[0][0] + prev_B*D*minus[0][1]),
                                        f*(prev_G*minus[0][1] + prev_B*minus[0][0])))
                    break
                prev_B, prev_G = _B, _G
    return sol


def diop_DN(D: int, N: int, t: Optional[Symbol] = None) -> list[tuple[Expr, Expr]]:
    """The fundamental solutions of ``x**2 - D*y**2 = N``: every solution
    for ``D < 0``, one of each class for ``D > 0`` not a square (the
    others are their products with the powers of the least solution of
    ``x**2 - D*y**2 = 1``), and the families in ``t`` when there are
    infinitely many solutions otherwise (``D = 0`` or ``N = 0`` with ``D``
    a square).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import diop_DN
    >>> diop_DN(13, -4), diop_DN(986, 1), diop_DN(-1, 25)
    ([(3, 1), (393, 109), (36, 10)], [(49299, 1570)], [(4, 3), (3, 4), (5, 0), (0, 5)])
    >>> diop_DN(4, 0)
    [(2*t, t)]
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_DN
    parameter = t if t is not None else Symbol('t', integer=True)
    if D == 0:
        if N < 0:
            return []
        if N == 0:
            return [(ZERO, parameter)]
        sN, exact = integer_nthroot(N, 2)
        return [(Integer(sN), parameter)] if exact else []
    if D > 0 and N == 0 and is_square(D):
        return [(mul(Integer(isqrt(D)), parameter), parameter)]
    return [(Integer(x), Integer(y)) for x, y in _diop_DN(D, N)]


def cornacchia(a: int, b: int, m: int) -> set[tuple[int, int]]:
    """The solutions of ``a*x**2 + b*y**2 = m`` in positive integers... or
    with a zero, ``x, y`` coprime (Cornacchia's algorithm); ``a, b > 0``.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import cornacchia
    >>> sorted(cornacchia(2, 3, 35)), sorted(cornacchia(1, 1, 25))
    ([(2, 3), (4, 1)], [(4, 3)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:cornacchia
    sols: set[tuple[int, int]] = set()
    if a + b > m:
        if a == 1:
            s, exact = integer_nthroot(m//a, 2)
            if exact:
                sols.add((s, 0))
            if a == b:
                return sols
        if m % b == 0:
            s, exact = integer_nthroot(m//b, 2)
            if exact:
                sols.add((0, s))
        return sols
    if gcd(a, m) != 1:
        return sols
    for t in sqrt_mod_all(-b*_inverse(a, m), m):
        if t < m//2:
            continue
        u, r = m, t
        while True:
            m1 = m - a*r**2
            if m1 > 0:
                break
            u, r = r, u % r
        m1, rest = divmod(m1, b)
        if rest:
            continue
        s, exact = integer_nthroot(m1, 2)
        if exact:
            if a == b and r < s:
                r, s = s, r
            sols.add((r, s))
    return sols


def _inverse(a: int, m: int) -> int:
    """The inverse of ``a`` modulo ``m``."""
    return pow(a, -1, m) if m > 1 else 0


def diop_bf_DN(D: int, N: int, t: Optional[Symbol] = None) -> list[tuple[Expr, Expr]]:
    """The fundamental solutions of ``x**2 - D*y**2 = N`` by the brute
    force search of Lagrange's bounds (one of each class), ``D > 0`` not a
    square.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import diop_bf_DN
    >>> diop_bf_DN(13, -4), diop_bf_DN(986, 1)
    ([(3, 1), (-3, 1), (36, 10)], [(49299, 1570)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_bf_DN
    if D <= 0 or is_square(D) or N == 0:
        return diop_DN(D, N, t)
    if abs(N) == 1:
        return diop_DN(D, N, t)
    u = _diop_DN(D, 1)[0][0]
    if N > 1:
        L1 = 0
        L2 = integer_nthroot(N*(u - 1)//(2*D), 2)[0] + 1
    else:
        L1, exact = integer_nthroot(-N//D, 2)
        if not exact or (-N) % D:
            L1, _ = integer_nthroot(-N//D, 2)
            if L1**2*D < -N:
                L1 += 1
        L2 = integer_nthroot(-N*(u + 1)//(2*D), 2)[0] + 1
    sol: list[tuple[Expr, Expr]] = []
    for y in range(L1, L2):
        value = N + D*y**2
        if value < 0:
            continue
        x, exact = integer_nthroot(value, 2)
        if exact:
            sol.append((Integer(x), Integer(y)))
            if not _equivalent(x, y, -x, y, D, N):
                sol.append((Integer(-x), Integer(y)))
    return sol


def _equivalent(u: int, v: int, r: int, s: int, D: int, N: int) -> bool:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:equivalent
    return (u*r - D*v*s) % N == 0 and (u*s - v*r) % N == 0


# ---------------------------------------------------------------------------
# binary quadratic equations

def _matmul(M: _Matrix, N: _Matrix) -> _Matrix:
    return ((M[0][0]*N[0][0] + M[0][1]*N[1][0], M[0][0]*N[0][1] + M[0][1]*N[1][1]),
            (M[1][0]*N[0][0] + M[1][1]*N[1][0], M[1][0]*N[0][1] + M[1][1]*N[1][1]))


def _matvec(M: _Matrix, v: _Vector) -> _Vector:
    return (M[0][0]*v[0] + M[0][1]*v[1], M[1][0]*v[0] + M[1][1]*v[1])


def _transformation_to_DN(a: int, b: int, c: int, d: int, e: int, f: int) -> tuple[_Matrix, _Vector]:
    """``(P, Q)`` with ``(x, y) = P*(X, Y) + Q`` taking ``a*x**2 + b*x*y +
    c*y**2 + d*x + e*y + f = 0`` to ``X**2 - D*Y**2 = N`` (times a
    constant)."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_transformation_to_DN
    a, b, c, d, e, f = _remove_gcd(a, b, c, d, e, f)
    one, zero = Fraction(1), Fraction(0)
    if not a:
        # SymPy divided by zero (sympy/sympy#32025 BQ5): x and y exchanged for c != 0, and x = u + v, y = u - v
        # for b*x*y + d*x + e*y + f, which is b*u**2 - b*v**2 + (d + e)*u + (d - e)*v + f
        if c:
            P_1, Q_1 = _transformation_to_DN(c, b, a, e, d, f)
            return (P_1[1], P_1[0]), (Q_1[1], Q_1[0])
        if not b:
            raise ValueError('not a binary quadratic equation')
        P_1, Q_1 = _transformation_to_DN(b, 0, -b, d + e, d - e, f)
        rotation: _Matrix = ((one, one), (one, -one))
        return _matmul(rotation, P_1), _matvec(rotation, Q_1)
    if b:
        B, C = _rational_pq(2*a, b)
        A, T = _rational_pq(a, B**2)
        A_0, B_0 = _transformation_to_DN(A*B, 0, B*(c*T - A*C**2), d*T, B*e*T - d*T*C, f*T*B)
        M: _Matrix = ((Fraction(1, B), Fraction(-C, B)), (zero, one))
        return _matmul(M, A_0), _matvec(M, B_0)
    if d:
        B, C = _rational_pq(2*a, d)
        A, T = _rational_pq(a, B**2)
        A_0, B_0 = _transformation_to_DN(A, 0, c*T, 0, e*T, f*T - A*C**2)
        M = ((Fraction(1, B), zero), (zero, one))
        v = _matvec(M, B_0)
        return _matmul(M, A_0), (v[0] - Fraction(C, B), v[1])
    if e:
        if not c:
            # a*x**2 + e*y + f: a parabola, no X**2 - D*Y**2 = N form (SymPy divided by zero)
            raise ValueError('a parabolic equation with a linear term has no form X**2 - D*Y**2 = N')
        B, C = _rational_pq(2*c, e)
        A, T = _rational_pq(c, B**2)
        A_0, B_0 = _transformation_to_DN(a*T, 0, A, 0, 0, f*T - A*C**2)
        M = ((one, zero), (zero, Fraction(1, B)))
        v = _matvec(M, B_0)
        return _matmul(M, A_0), (v[0], v[1] - Fraction(C, B))
    return ((Fraction(1, a), zero), (zero, one)), (zero, zero)


def _find_DN(a: int, b: int, c: int, d: int, e: int, f: int) -> tuple[int, int]:
    """``(D, N)`` of the equation ``X**2 - D*Y**2 = N`` to which
    :func:`_transformation_to_DN` takes the quadratic."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_find_DN
    P, Q = _transformation_to_DN(a, b, c, d, e, f)
    (p11, p12), (p21, p22) = P
    q1, q2 = Q
    cX2 = a*p11**2 + b*p11*p21 + c*p21**2
    cY2 = a*p12**2 + b*p12*p22 + c*p22**2
    c1 = a*q1**2 + b*q1*q2 + c*q2**2 + d*q1 + e*q2 + f
    D, N = -cY2/cX2, -c1/cX2
    if D.denominator != 1 or N.denominator != 1:
        raise ValueError('the reduction to x**2 - D*y**2 = N failed')
    return D.numerator, N.numerator


def _binary_coefficients(eq: DiophantineEquation) -> tuple[int, int, int, int, int, int]:
    return (eq.coeff(2, 0), eq.coeff(1, 1), eq.coeff(0, 2), eq.coeff(1, 0), eq.coeff(0, 1), eq.coeff(0, 0))


def transformation_to_DN(eq: ExprLike) -> tuple[list[list[Expr]], list[Expr]]:
    """The matrix ``P`` and the vector ``Q`` with ``(x, y) = P*(X, Y) + Q``
    taking a binary quadratic equation to ``X**2 - D*Y**2 = N``.

    Without ``x**2`` the unknowns are exchanged, and ``b*x*y + d*x + e*y
    + f`` is first written in ``x = u + v``, ``y = u - v`` (SymPy divided
    by zero). A parabolic equation (``b**2 = 4*a*c``) whose linear part is
    not a multiple of the square's has no such form: ``ValueError``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import transformation_to_DN, find_DN
    >>> x, y = symbols('x y')
    >>> transformation_to_DN(x**2 - 3*x*y - y**2 - 2*y + 1)
    ([[1/26, 3/26], [0, 1/13]], [-6/13, -4/13])
    >>> find_DN(x**2 - 3*x*y - y**2 - 2*y + 1)
    (13, -884)
    >>> transformation_to_DN(x*y + 1), find_DN(x*y + 1)
    (([[1, 1], [1, -1]], [0, 0]), (1, -1))
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:transformation_to_DN
    equation = DiophantineEquation(eq)
    if equation.kind != BINARY_QUADRATIC:
        raise ValueError('not a binary quadratic equation: %s' % (eq,))
    P, Q = _transformation_to_DN(*_binary_coefficients(equation))
    return [[_expr(v) for v in row] for row in P], [_expr(v) for v in Q]


def find_DN(eq: ExprLike) -> tuple[int, int]:
    """``(D, N)`` of the equation ``X**2 - D*Y**2 = N`` equivalent to a
    binary quadratic equation (see :func:`transformation_to_DN`)."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:find_DN
    equation = DiophantineEquation(eq)
    if equation.kind != BINARY_QUADRATIC:
        raise ValueError('not a binary quadratic equation: %s' % (eq,))
    return _find_DN(*_binary_coefficients(equation))


def _integral(v: Fraction) -> bool:
    return v.denominator == 1


def _quadratic_integer_roots(a: int, b: int, c: int) -> list[int]:
    """The integer roots of ``a*z**2 + b*z + c``, ``a != 0``."""
    disc = b*b - 4*a*c
    if disc < 0:
        return []
    r = isqrt(disc)
    if r*r != disc:
        return []
    roots = set()
    for num in (-b + r, -b - r):
        if num % (2*a) == 0:
            roots.add(num//(2*a))
    return sorted(roots)


def _binary_quadratic(A: int, B: int, C: int, D: int, E: int, F: int, t: Symbol
                      ) -> set[tuple[Expr, Expr]]:
    """Every solution of ``A*x**2 + B*x*y + C*y**2 + D*x + E*y + F = 0``
    (degree 2), with the parameter ``t`` for the families."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:BinaryQuadratic.solve
    A, B, C, D, E, F = _remove_gcd(A, B, C, D, E, F)
    result: set[tuple[Expr, Expr]] = set()
    discr = B**2 - 4*A*C
    if A == 0 and C == 0 and B != 0:
        if D*E - B*F == 0:
            q, r = divmod(E, B)
            if not r:
                result.add((Integer(-q), t))
            q, r = divmod(D, B)
            if not r:
                result.add((t, Integer(-q)))
        else:
            n = D*E - B*F
            for d in divisors(n) + [-d for d in divisors(n)]:
                x0, r = divmod(d - E, B)
                if not r:
                    q, r = divmod(n, d)
                    if not r:
                        y0, r = divmod(q - D, B)
                        if not r:
                            result.add((Integer(x0), Integer(y0)))
    elif discr == 0:
        if A == 0:
            return {(v, u) for u, v in _binary_quadratic(C, B, A, E, D, F, t)}
        g = _sign(A)*gcd(A, C)
        a = A//g
        c = C//g
        e = _sign(B)*_sign(A)
        sqa = isqrt(a)
        sqc = isqrt(c)
        _c = e*sqc*D - sqa*E
        if not _c:
            t0 = Symbol('t_0', integer=True)
            for root in _quadratic_integer_roots(sqa*g, D, sqa*F):
                line = _linear_solution([sqa, e*sqc], root, [t0])
                if line is not None:
                    result.add((line[0], line[1]))
        else:
            for z0 in range(abs(_c)):
                if (sqa*g*z0**2 + D*z0 + sqa*F) % _c == 0 and (e*sqc*g*z0**2 + E*z0 + e*sqc*F) % _c == 0:
                    x = add(mul(Integer(-e*sqc*g*_c), power(t, 2)), mul(Integer(-(E + 2*e*sqc*g*z0)), t),
                            Integer(-((e*sqc*g*z0**2 + E*z0 + e*sqc*F)//_c)))
                    y = add(mul(Integer(sqa*g*_c), power(t, 2)), mul(Integer(D + 2*sqa*g*z0), t),
                            Integer((sqa*g*z0**2 + D*z0 + sqa*F)//_c))
                    result.add((x, y))
    elif is_square(discr):
        if A == 0:
            return {(v, u) for u, v in _binary_quadratic(C, B, A, E, D, F, t)}
        # 4*A*r**2*f = U*V - N with u = 2*A*x + (B + r)*y, v = 2*A*x + (B - r)*y,
        # U = r*u + b1, V = r*v + a1 (the form is the product of two linear factors)
        r = isqrt(discr)
        a1 = D*(r - B) + 2*A*E
        b1 = D*(B + r) - 2*A*E
        N = a1*b1 - r*4*A*F*r
        if N:
            for U in divisors(N) + [-d for d in divisors(N)]:
                V = N//U
                if (U - b1) % r or (V - a1) % r:
                    continue
                u, v = (U - b1)//r, (V - a1)//r
                xn, yn = u*(r - B) + v*(B + r), u - v
                if xn % (4*A*r) == 0 and yn % (2*r) == 0:
                    result.add((Integer(xn//(4*A*r)), Integer(yn//(2*r))))
        else:
            for value, slope in ((-b1, B + r), (-a1, B - r)):
                if value % r:
                    continue
                line = _linear_solution([2*A, slope], value//r, [t])
                if line is not None:
                    result.add(_line(line[0], line[1]))
    else:
        P, Q = _transformation_to_DN(A, B, C, D, E, F)
        DD, N = _find_DN(A, B, C, D, E, F)
        pell = _diop_DN(DD, N)
        if DD < 0:
            for x0, y0 in pell:
                for X in {-x0, x0}:
                    for Y in {-y0, y0}:
                        s = _matvec(P, (Fraction(X), Fraction(Y)))
                        s = (s[0] + Q[0], s[1] + Q[1])
                        if _integral(s[0]) and _integral(s[1]):
                            result.add((Integer(s[0].numerator), Integer(s[1].numerator)))
        else:
            solutions = set(pell) | {(-X, -Y) for X, Y in pell}
            T, U = _diop_DN(DD, 1)[0]
            entries = [P[0][0], P[0][1], P[1][0], P[1][1], Q[0], Q[1]]
            if all(_integral(v) for v in entries):
                for X, Y in sorted(solutions):
                    result.add(_pell_family(P, Q, DD, X, Y, T, U, t))
            else:
                L = lcm(*[v.denominator for v in entries])
                k = 1
                T_k, U_k = T, U
                while (T_k - 1) % L != 0 or U_k % L != 0:
                    T_k, U_k = T_k*T + DD*U_k*U, T_k*U + U_k*T
                    k += 1
                for X, Y in sorted(solutions):
                    for _ in range(k):
                        s = _matvec(P, (Fraction(X), Fraction(Y)))
                        if _integral(s[0] + Q[0]) and _integral(s[1] + Q[1]):
                            result.add(_pell_family(P, Q, DD, X, Y, T_k, U_k, t))
                        X, Y = X*T + DD*U*Y, X*U + Y*T
    return result


def _line(x: Expr, y: Expr) -> tuple[Expr, Expr]:
    x2, y2 = _canonical_signs((x, y))
    return x2, y2


def _pell_family(P: _Matrix, Q: _Vector, D: int, X: int, Y: int, T: int, U: int, t: Symbol) -> tuple[Expr, Expr]:
    """``P*(X_t, Y_t) + Q`` for the solutions ``X_t + Y_t*sqrt(D) = (X +
    Y*sqrt(D))*(T + U*sqrt(D))**t`` of ``X**2 - D*Y**2 = N``."""
    # X_t = ((X + Y*r)*u**t + (X - Y*r)*v**t)/2, Y_t = ((X + Y*r)*u**t -
    # (X - Y*r)*v**t)/(2*r) with r = sqrt(D), v the conjugate of u: each
    # coordinate is (a + b*r)*u**t + (a - b*r)*v**t + c, written expanded
    # without expanding the products (which is slow for long periods)
    root = sqrt(Integer(D))
    u = power(add(Integer(T), mul(Integer(U), root)), t)
    v = power(add(Integer(T), mul(Integer(-U), root)), t)
    coordinates: list[Expr] = []
    for i in range(2):
        a = P[i][0]*Fraction(X, 2) + P[i][1]*Fraction(Y, 2)
        b = P[i][0]*Fraction(Y, 2) + P[i][1]*Fraction(X, 2*D)
        coordinates.append(add(mul(_expr(a), u), mul(_expr(b), root, u), mul(_expr(a), v),
                               mul(_expr(-b), root, v), _expr(Q[i])))
    return coordinates[0], coordinates[1]


def _solve_binary_quadratic(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    t = _parameter(param.name, eq.symbols)
    return {(x, y) for x, y in _binary_quadratic(*_binary_coefficients(eq), t)}


def diop_quadratic(eq: ExprLike, param: Optional[Symbol] = None) -> set[Solution]:
    """Every solution of a binary quadratic equation, with the parameter
    ``param`` (``t``) in the families.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_quadratic
    >>> x, y = symbols('x y')
    >>> sorted(diop_quadratic(x*y + 2*x - 3*y + 1))
    [(-4, -1), (2, 5), (4, -9), (10, -3)]
    >>> diop_quadratic(x**2 - 2*x*y + y**2 - x)
    {(t**2, t**2 - t)}
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_quadratic
    equation = DiophantineEquation(eq)
    if equation.kind != BINARY_QUADRATIC:
        raise ValueError('not a binary quadratic equation: %s' % (eq,))
    return _solve_binary_quadratic(equation, param if param is not None else Symbol('t', integer=True))


# ---------------------------------------------------------------------------
# homogeneous ternary quadratics

def _ternary_form(eq: DiophantineEquation) -> TernaryForm:
    return (eq.square(0), eq.square(1), eq.square(2), eq.product(0, 1), eq.product(0, 2), eq.product(1, 2))


def _kernel(form: TernaryForm) -> Optional[tuple[int, int, int]]:
    """A primitive integer vector spanning the kernel of the matrix of a
    form of rank 2, or ``None`` for a form of another rank."""
    a, b, c, d, e, f = form
    rows = [(2*a, d, e), (d, 2*b, f), (e, f, 2*c)]
    for i in range(3):
        for j in range(i + 1, 3):
            u, v = rows[i], rows[j]
            w = (u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0])
            if any(w):
                g = gcd(gcd(w[0], w[1]), w[2])
                k = (w[0]//g, w[1]//g, w[2]//g)
                if all(sum(r[m]*k[m] for m in range(3)) == 0 for r in rows):
                    return k
                return None
    return None


def _plane_point(form: TernaryForm) -> Optional[tuple[int, int, int]]:
    """A primitive zero of a form of rank 1, ``c*L**2`` (a vector
    orthogonal to a row of its matrix), or ``None`` for another rank."""
    a, b, c, d, e, f = form
    rows = [(2*a, d, e), (d, 2*b, f), (e, f, 2*c)]
    nonzero = [r for r in rows if any(r)]
    if not nonzero:
        return None
    r = nonzero[0]
    if any(r[i]*s[j] != r[j]*s[i] for s in rows for i in range(3) for j in range(3)):
        return None
    v = (r[1], -r[0], 0) if r[0] or r[1] else (1, 0, 0)
    g = gcd(gcd(v[0], v[1]), v[2])
    return v[0]//g, v[1]//g, v[2]//g


def _reducible_solutions(eq: DiophantineEquation, param: Symbol) -> Optional[set[Solution]]:
    """The solutions of a quadratic form which is a product of rational
    linear forms (or a multiple of the square of one), as the union of
    those of the linear factors, the unknowns which a factor does not
    contain free; ``None`` for an irreducible form."""
    factors = factor_list(eq.equation, *eq.symbols)[1]
    if sum(e for _, e in factors) < 2:
        return None
    result: set[Solution] = set()
    for factor, _ in factors:
        own = [v for v in eq.symbols if factor.has(v)]
        for solution in _solve_linear(DiophantineEquation(factor, own), param):
            merged = _merge(eq.symbols, own, solution)
            if merged is not None:
                result.add(merged)
    return result


def _solve_ternary_quadratic(eq: DiophantineEquation, param: Optional[Symbol] = None) -> set[Solution]:
    form = _ternary_form(eq)
    k, p, q = (_parameter(name, eq.symbols) for name in ('k', 'p', 'q'))
    families = cone_families(form)
    if families is None:
        # a form of determinant 0 may be a pair of rational planes (x*y + x*z): their points, which the kernel
        # alone missed (diop_solve; diophantine factors first; found with sympy/sympy#32025 TQ7)
        reducible = _reducible_solutions(eq, param if param is not None else Symbol('t', integer=True))
        if reducible is not None:
            return reducible
        kernel = _kernel(form)
        if kernel is None:
            raise NotImplementedError('the cone %s = 0 is too large or degenerate' % (eq.equation,))
        # an irreducible form of rank 2 is anisotropic on a plane: its zeros are its kernel
        return {tuple(mul(Integer(c), k) for c in kernel)}
    if not families:
        return {(ZERO, ZERO, ZERO)}
    result: set[Solution] = set()
    for family in families:
        values = [mul(k, add(mul(Integer(g[0]), power(p, 2)), mul(Integer(g[1]), p, q),
                             mul(Integer(g[2]), power(q, 2))))
                  for g in family]
        result.add(tuple(expand(v) for v in values))
    return result


def diop_ternary_quadratic(eq: ExprLike) -> Optional[tuple[int, int, int]]:
    """A primitive solution other than ``(0, 0, 0)`` of a homogeneous
    ternary quadratic equation, or ``None`` when there is none (all
    integers: SymPy returned a free symbol for ``x*y + x*z``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_ternary_quadratic
    >>> x, y, z = symbols('x y z')
    >>> s = diop_ternary_quadratic(x**2 + 3*y**2 - z**2)
    >>> s[0]**2 + 3*s[1]**2 - s[2]**2, s != (0, 0, 0)
    (0, True)
    >>> diop_ternary_quadratic(x**2 + y**2 - 3*z**2) is None
    True
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_ternary_quadratic
    equation = DiophantineEquation(eq)
    if equation.kind not in (HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL):
        raise ValueError('not a homogeneous ternary quadratic equation: %s' % (eq,))
    form = _ternary_form(equation)
    families = cone_families(form)
    if families is None:
        kernel = _kernel(form)
        if kernel is None:
            kernel = _plane_point(form)
        if kernel is None:
            raise NotImplementedError('the cone %s = 0 is too large or degenerate' % (eq,))
        return kernel
    for family in families:
        for p, q in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2)):
            v = tuple(g[0]*p*p + g[1]*p*q + g[2]*q*q for g in family)
            if any(v):
                # primitive, as SymPy's Holzer-reduced base solutions
                g = gcd(gcd(v[0], v[1]), v[2])
                return v[0]//g, v[1]//g, v[2]//g
    return None


# ---------------------------------------------------------------------------
# the general Pythagorean equation

def _solve_general_pythagorean(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:GeneralPythagorean.solve
    n = eq.dimension
    coeff = [eq.square(i) for i in range(n)]
    if _sign(coeff[0]) + _sign(coeff[1]) + _sign(coeff[2]) < 0:
        coeff = [-c for c in coeff]
    index = 0
    for i, c in enumerate(coeff):
        if c < 0:
            index = i
    m = [_parameter('%s%d' % (param.name, i), eq.symbols) for i in range(1, n)]
    ith = add(*[power(m_i, 2) for m_i in m])
    L: list[Expr] = [add(ith, mul(Integer(-2), power(m[n - 2], 2)))]
    L.extend(mul(Integer(2), m[i], m[n - 2]) for i in range(n - 2))
    sol = L[:index] + [ith] + L[index:]
    ell = 1
    for i, c in enumerate(coeff):
        s = isqrt(abs(c))
        if i == index or (index > 0 and i == 0) or (index == 0 and i == 1):
            ell = lcm(ell, s)
        else:
            ell = lcm(ell, s if s % 2 else s//2)
    return {tuple(expand(mul(Rational(ell, isqrt(abs(c))), v)) for v, c in zip(sol, coeff))}


def diop_general_pythagorean(eq: ExprLike, param: Optional[Symbol] = None) -> Solution:
    """SymPy's family of solutions of ``a1**2*x1**2 + ... + a(n-1)**2*x(n-1)**2
    = an**2*xn**2`` in the parameters ``m1, m2, ...``; it covers every
    solution up to a rational factor only (not ``(1, 2, 2, 3)`` of ``a**2 +
    b**2 + c**2 = d**2``, whose values ``2*m1*m3, 2*m2*m3`` are even), so
    that :func:`diophantine` does not return it: see
    :mod:`~sympy_extras.solvers.diophantine_quadratic` for the complete
    families in four unknowns.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_general_pythagorean
    >>> a, b, c, d = symbols('a b c d')
    >>> diop_general_pythagorean(a**2 + b**2 + c**2 - d**2)
    (m1**2 + m2**2 - m3**2, 2*m1*m3, 2*m2*m3, m1**2 + m2**2 + m3**2)
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_pythagorean
    equation = DiophantineEquation(eq)
    if equation.kind != GENERAL_PYTHAGOREAN:
        raise ValueError('not a general Pythagorean equation: %s' % (eq,))
    return next(iter(_solve_general_pythagorean(equation, param if param is not None else Symbol('m'))))


# ---------------------------------------------------------------------------
# sums of squares and of powers

def prime_as_sum_of_two_squares(p: int) -> Optional[tuple[int, int]]:
    """``(a, b)`` with ``a**2 + b**2 = p``, ``a < b``, for a prime ``p = 1``
    modulo 4; ``None`` for another ``p = 3`` modulo 4 or even.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import prime_as_sum_of_two_squares
    >>> prime_as_sum_of_two_squares(7), prime_as_sum_of_two_squares(5), prime_as_sum_of_two_squares(1000000009)
    (None, (1, 2), (3747, 31400))
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:prime_as_sum_of_two_squares
    if p % 4 != 1:
        return None
    if not isprime(p):
        raise ValueError('p should be a prime number')
    if p % 8 == 5:
        b = 2
    elif p % 12 == 5:
        b = 3
    elif p % 5 in (2, 3):
        b = 5
    else:
        b = 7
        while jacobi_symbol(b, p) == 1:
            b = nextprime(b)
    b = pow(b, p >> 2, p)
    a = p
    while b**2 > p:
        a, b = b, a % b
    return a % b, b


def _remove(n: int, d: int) -> tuple[int, int]:
    """``(m, v)`` with ``n = m*d**v`` and ``d`` not dividing ``m``."""
    v = 0
    while n and n % d == 0:
        n //= d
        v += 1
    return n, v


def sum_of_three_squares(n: int) -> Optional[tuple[int, int, int]]:
    """``(a, b, c)`` with ``a**2 + b**2 + c**2 = n``, ``0 <= a <= b <= c``;
    ``None`` when ``n = 4**k*(8*m + 7)``.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import sum_of_three_squares
    >>> sum_of_three_squares(44542), sum_of_three_squares(7)
    ((18, 37, 207), None)
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_three_squares
    special = {1: (0, 0, 1), 2: (0, 1, 1), 3: (1, 1, 1), 10: (0, 1, 3), 34: (3, 3, 4), 58: (0, 3, 7),
               85: (0, 6, 7), 130: (0, 3, 11), 214: (3, 6, 13), 226: (8, 9, 9), 370: (8, 9, 15),
               526: (6, 7, 21), 706: (15, 15, 16), 730: (0, 1, 27), 1414: (6, 17, 33), 1906: (13, 21, 36),
               2986: (21, 32, 39), 9634: (56, 57, 57)}
    if n < 0:
        raise ValueError('n should be a non-negative integer')
    if n == 0:
        return 0, 0, 0
    n, e = _remove(n, 4)
    v = 1 << e
    if n % 8 == 7:
        return None
    if n in special:
        a, b, c = special[n]
        return v*a, v*b, v*c
    s, exact = integer_nthroot(n, 2)
    if exact:
        return 0, 0, v*s
    if n % 8 == 3:
        if not s % 2:
            s -= 1
        for x in range(s, -1, -2):
            N = (n - x**2)//2
            if isprime(N):
                two = prime_as_sum_of_two_squares(N)
                if two is not None:
                    y, z = two
                    a, b, c = sorted([v*x, v*(y + z), v*abs(y - z)])
                    return a, b, c
        raise RuntimeError('no representation of %d found' % n)
    if not n % 2 ^ s % 2:
        s -= 1
    for x in range(s, -1, -2):
        N = n - x**2
        if isprime(N):
            two = prime_as_sum_of_two_squares(N)
            if two is not None:
                y, z = two
                a, b, c = sorted([v*x, v*y, v*z])
                return a, b, c
    raise RuntimeError('no representation of %d found' % n)


def sum_of_four_squares(n: int) -> tuple[int, int, int, int]:
    """``(a, b, c, d)`` with ``a**2 + b**2 + c**2 + d**2 = n``, sorted.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import sum_of_four_squares
    >>> sum_of_four_squares(3456), sum_of_four_squares(1294585930293)
    ((8, 8, 32, 48), (0, 1234, 2161, 1137796))
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_four_squares
    if n < 0:
        raise ValueError('n should be a non-negative integer')
    if n == 0:
        return 0, 0, 0, 0
    n, e = _remove(n, 4)
    v = 1 << e
    if n % 8 == 7:
        d = 2
        n = n - 4
    elif n % 8 in (2, 6):
        d = 1
        n = n - 1
    else:
        d = 0
    three = sum_of_three_squares(n)
    if three is None:
        raise RuntimeError('no representation of %d found' % n)
    x, y, z = three
    a, b, c, w = sorted([v*d, v*x, v*y, v*z])
    return a, b, c, w


def _ordered_partitions(n: int, m: Optional[int], least: int = 1) -> Iterator[tuple[int, ...]]:
    """The partitions of ``n`` into ``m`` parts (any number when ``m`` is
    ``None``) of at least ``least``, in increasing order."""
    if m is None:
        if n == 0:
            yield ()
            return
        for first in range(least, n + 1):
            for rest in _ordered_partitions(n - first, None, first):
                yield (first,) + rest
        return
    if m == 0:
        if n == 0:
            yield ()
        return
    for first in range(least, n//m + 1):
        for rest in _ordered_partitions(n - first, m - 1, first):
            yield (first,) + rest


def partition(n: int, k: Optional[int] = None, zeros: bool = False) -> Iterator[tuple[int, ...]]:
    """The partitions of ``n`` into ``k`` positive parts (any number when
    ``k`` is ``None``) in increasing order; with ``zeros``, into at most
    ``k`` parts padded with zeros.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import partition
    >>> list(partition(5, 3)), list(partition(4, 2, zeros=True))
    ([(1, 1, 3), (1, 2, 2)], [(0, 4), (1, 3), (2, 2)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:partition
    if not zeros or k is None:
        yield from _ordered_partitions(n, k)
        return
    for m in range(1, k + 1):
        for i in _ordered_partitions(n, m):
            yield (0,)*(k - len(i)) + i


def _can_do_sum_of_squares(n: int, k: int) -> bool:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:_can_do_sum_of_squares
    if k < 1 or n < 0:
        return False
    if n == 0:
        return True
    if k == 1:
        return is_square(n)
    if k == 2:
        if n in (1, 2):
            return True
        return all(p % 4 != 3 or e % 2 == 0 for p, e in factorint(n).items())
    if k == 3:
        return _remove(n, 4)[0] % 8 != 7
    return True


def power_representation(n: int, p: int, k: int, zeros: bool = False) -> Iterator[tuple[int, ...]]:
    """The ``k``-tuples of positive integers in increasing order whose
    ``p``-th powers add up to ``n``; with ``zeros``, also those with
    zeros (in front).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import power_representation
    >>> list(power_representation(1729, 3, 2)), list(power_representation(16, 4, 2, zeros=True))
    ([(9, 10), (1, 12)], [(0, 2)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:power_representation
    if n < 0:
        if p % 2:
            for t in power_representation(-n, p, k, zeros):
                yield tuple(-i for i in t)
        return
    if p < 1 or k < 1:
        raise ValueError('Expecting positive integers for `(p, k)`, but got `(%s, %s)`' % (p, k))
    if n == 0:
        if zeros:
            yield (0,)*k
        return
    if k == 1:
        if p == 1:
            yield (n,)
        elif n == 1:
            yield (1,)
        else:
            be = perfect_power(n)
            if be:
                b, e = be
                d, r = divmod(e, p)
                if not r:
                    yield (b**d,)
        return
    if p == 1:
        yield from partition(n, k, zeros=zeros)
        return
    if p == 2:
        if k == 3:
            n, e = _remove(n, 4)
            if e:
                v = 1 << e
                for t in power_representation(n, p, k, zeros):
                    yield tuple(i*v for i in t)
                return
        if not _can_do_sum_of_squares(n, k):
            return
        if not zeros:
            if n > 33 and k >= 5 and k <= n and n - k in (13, 10, 7, 5, 4, 2, 1):
                # Todd G. Will, "When Is n^2 a Sum of k Squares?"
                return
            if k == 4 and (n in (1, 3, 5, 9, 11, 17, 29, 41) or _remove(n, 4)[0] in (2, 6, 14)):
                return
            if k == 3 and n in (1, 2, 5, 10, 13, 25, 37, 58, 85, 130):
                return
        if k == 2 and n > 2 and isprime(n):
            two = prime_as_sum_of_two_squares(n)
            if two is not None:
                yield two
            return
    if k == 2 and p > 2:
        be = perfect_power(n)
        if be and be[1] % p == 0:
            # Fermat's last theorem: only the representations with a zero
            if zeros:
                yield (0, be[0]**(be[1]//p))
            return
    if n >= k:
        a = integer_nthroot(n - (k - 1), p)[0]
        for t in _pow_rep_recursive(a, k, n, [], p):
            yield tuple(reversed(t))
    if zeros:
        a = integer_nthroot(n, p)[0]
        for i in range(1, k):
            for t in _pow_rep_recursive(a, i, n, [], p):
                yield tuple(reversed(t + (0,)*(k - i)))


def _pow_rep_recursive(n_i: int, k: int, n_remaining: int, terms: list[int], p: int) -> Iterator[tuple[int, ...]]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:pow_rep_recursive
    if n_i <= 0 or k <= 0:
        return
    if n_remaining < k:
        return
    if k*n_i**p < n_remaining:
        return
    if k == 1:
        next_term, exact = integer_nthroot(n_remaining, p)
        if exact and next_term <= n_i:
            yield tuple(terms + [next_term])
        return
    for next_term in range(1, n_i + 1):
        residual = n_remaining - next_term**p
        if residual < 0:
            break
        yield from _pow_rep_recursive(next_term, k - 1, residual, terms + [next_term], p)


def sum_of_squares(n: int, k: int, zeros: bool = False) -> Iterator[tuple[int, ...]]:
    """The representations of ``n`` as a sum of ``k`` squares of positive
    integers (and of zeros with ``zeros``), each in increasing order.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import sum_of_squares
    >>> list(sum_of_squares(25, 2)), list(sum_of_squares(25, 2, zeros=True))
    ([(3, 4)], [(3, 4), (0, 5)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:sum_of_squares
    yield from power_representation(n, 2, k, zeros)


def _solve_sum_of_powers(eq: DiophantineEquation, p: int, limit: Optional[int]) -> set[Solution]:
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:GeneralSumOfSquares.solve
    n = -eq.constant
    result: set[Solution] = set()
    if n < 0 or (limit is not None and limit < 1):
        return result
    signs = [-1 if s.is_nonpositive is True else 1 for s in eq.symbols]
    for t in power_representation(n, p, eq.dimension, zeros=True):
        result.add(tuple(Integer(signs[i]*j) for i, j in enumerate(t)))
        if limit is not None and len(result) >= limit:
            break
    return result


def diop_general_sum_of_squares(eq: ExprLike, limit: Optional[int] = 1) -> set[Solution]:
    """At most ``limit`` (all with ``None``) of the solutions of ``x1**2 +
    ... + xn**2 = k`` in nonnegative values in increasing order.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_general_sum_of_squares
    >>> a, b, c, d, e = symbols('a b c d e')
    >>> diop_general_sum_of_squares(a**2 + b**2 + c**2 + d**2 + e**2 - 2345)
    {(15, 22, 22, 24, 24)}
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_sum_of_squares
    equation = DiophantineEquation(eq)
    if equation.kind != GENERAL_SUM_OF_SQUARES:
        raise ValueError('not a sum of squares: %s' % (eq,))
    return _solve_sum_of_powers(equation, 2, limit)


def diop_general_sum_of_even_powers(eq: ExprLike, limit: Optional[int] = 1) -> set[Solution]:
    """At most ``limit`` (all with ``None``) of the solutions of ``x1**e +
    ... + xn**e = k``, ``e`` even, in nonnegative values in increasing
    order, zeros included (SymPy leaves out the solutions with a zero).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_general_sum_of_even_powers
    >>> a, b = symbols('a b')
    >>> diop_general_sum_of_even_powers(a**4 + b**4 - (2**4 + 3**4))
    {(2, 3)}
    >>> diop_general_sum_of_even_powers(a**4 + b**4 - 16, None)
    {(0, 2)}
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_general_sum_of_even_powers
    equation = DiophantineEquation(eq)
    if equation.kind != GENERAL_SUM_OF_EVEN_POWERS:
        raise ValueError('not a sum of even powers: %s' % (eq,))
    return _solve_sum_of_powers(equation, equation.total_degree, limit)


# ---------------------------------------------------------------------------
# binary forms F(x, y) = m of degree 3 or more

def _form_and_constant(eq: DiophantineEquation) -> tuple[Expr, int]:
    """``(F, m)`` for ``F(x, y) - m = 0``; ``NotImplementedError`` when
    the terms which are not constant do not all have the same degree."""
    degrees = {sum(m) for m in eq.coefficients if sum(m)}
    if len(degrees) != 1:
        raise NotImplementedError('No solver has been written for %s with terms of degrees %s.'
                                  % (eq.kind, sorted(degrees)))
    x, y = eq.symbols
    form = add(*[mul(Integer(c), power(x, m[0]), power(y, m[1])) for m, c in eq.coefficients.items() if sum(m)])
    return form, -eq.constant


def _integer_points_on_line(form: Expr, m: int, x: Symbol, y: Symbol, a: int, b: int, d: int, t: Symbol
                            ) -> set[tuple[Expr, Expr]]:
    """The solutions of ``F(x, y) = m`` with ``a*x + b*y = d``."""
    line = _linear_solution([a, b], d, [t])
    if line is None:
        return set()
    px, py = line
    restricted = expand(add(to_expr(form.subs({x: px, y: py})), Integer(-m)))
    if restricted == ZERO:
        return {_line(px, py)}
    points: set[tuple[Expr, Expr]] = set()
    if not restricted.has(t):
        return points
    for root in _integer_roots(restricted, t):
        points.add((to_expr(px.subs(t, Integer(root))), to_expr(py.subs(t, Integer(root)))))
    return points


def _check_point(form: Expr, m: int, x: Symbol, y: Symbol, point: tuple[Expr, Expr]) -> bool:
    return expand(add(to_expr(form.subs({x: point[0], y: point[1]})), Integer(-m))) == ZERO


def _form_coefficient(poly: Poly, monomial: tuple[int, int]) -> int:
    """The integer coefficient of a monomial of a form in two variables."""
    c = poly.coeff_monomial(monomial)
    if not isinstance(c, Integer):
        raise NotImplementedError('the form %s has coefficients which are not integers' % (poly.as_expr(),))
    return c.p


def _solve_binary_form(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    """The solutions of ``F(x, y) = m`` for a binary form ``F`` of degree
    ``n >= 3``."""
    from sympy_extras.solvers.thue_equation import thue
    form, m = _form_and_constant(eq)
    x, y = eq.symbols
    t = _parameter(param.name, eq.symbols)
    content, factors = factor_list(form, x, y)
    if not isinstance(content, Integer):
        raise NotImplementedError('the form %s has no integer content' % (form,))
    result: set[tuple[Expr, Expr]] = set()
    if m == 0:
        # F = 0: the lines of its linear factors, (0, 0) otherwise
        result.add((ZERO, ZERO))
        for factor, _ in factors:
            poly = Poly(factor, x, y)
            if poly.total_degree() == 1:
                a, b = _form_coefficient(poly, (1, 0)), _form_coefficient(poly, (0, 1))
                line = _linear_solution([a, b], 0, [t])
                if line is not None:
                    result.add(_line(line[0], line[1]))
        return set(result)
    if m % content.p:
        return set()
    rest = m//content.p
    values = sorted(set(divisors(rest)) | {-d for d in divisors(rest)})
    polys = [(Poly(f, x, y), e.p if isinstance(e, Integer) else 1) for f, e in factors]
    linear = [p for p, _ in polys if p.total_degree() == 1]
    if linear:
        p = linear[0]
        a, b = _form_coefficient(p, (1, 0)), _form_coefficient(p, (0, 1))
        for d in values:
            result |= _integer_points_on_line(form, m, x, y, a, b, d, t)
        return set(result)
    high = [p for p, _ in polys if p.total_degree() >= 3]
    if high:
        factor = high[0].as_expr()
        for d in values:
            for X, Y in thue(factor, d, x, y):
                point = (Integer(X), Integer(Y))
                if _check_point(form, m, x, y, point):
                    result.add(point)
        return set(result)
    quadratics = [p for p, _ in polys]
    for q in quadratics:
        A, B, C = _form_coefficient(q, (2, 0)), _form_coefficient(q, (1, 1)), _form_coefficient(q, (0, 2))
        if B*B - 4*A*C < 0:
            for d in values:
                for candidate in _binary_quadratic(A, B, C, 0, 0, -d, t):
                    if _check_point(form, m, x, y, candidate):
                        result.add(candidate)
            return set(result)
    if len(polys) == 1:
        q, e = polys[0]
        A, B, C = _form_coefficient(q, (2, 0)), _form_coefficient(q, (1, 1)), _form_coefficient(q, (0, 2))
        for d in values:
            if d**e == rest:
                result |= _binary_quadratic(A, B, C, 0, 0, -d, t)
        return set(result)
    raise NotImplementedError('No solver has been written for a product of indefinite binary quadratic forms.')


# ---------------------------------------------------------------------------
# solving by type

def _solve(eq: DiophantineEquation, param: Symbol) -> set[Solution]:
    """The solutions of an equation of a known type, without factoring."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_solve
    kind = eq.kind
    # task DA: the quadratics in three or more unknowns (solvers/diophantine_quadratic.py)
    from sympy_extras.solvers import diophantine_quadratic
    if diophantine_quadratic.handles_quadratic(eq):
        return diophantine_quadratic.solve_quadratic(eq, param)
    # task DB: two unknowns with terms of several degrees (y**2 = x**3 + k, Runge's method, bounded curves,
    # shifted binary forms) go to diophantine_curves
    if eq.dimension == 2 and kind in (None, CUBIC_THUE, BINARY_FORM) and len({sum(m) for m in eq.coefficients
                                                                             if sum(m)}) > 1:
        from sympy_extras.solvers.diophantine_curves import solve_curve
        return solve_curve(eq, param)
    if kind == LINEAR:
        return _solve_linear(eq, param)
    if kind == BINARY_QUADRATIC:
        return _solve_binary_quadratic(eq, param)
    if kind in (HOMOGENEOUS_TERNARY_QUADRATIC, HOMOGENEOUS_TERNARY_QUADRATIC_NORMAL):
        return _solve_ternary_quadratic(eq, param)
    if kind == GENERAL_PYTHAGOREAN:
        return _solve_general_pythagorean(eq, param)
    if kind == UNIVARIATE:
        return _solve_univariate(eq)
    if kind == GENERAL_SUM_OF_SQUARES:
        return _solve_sum_of_powers(eq, 2, None)
    if kind == GENERAL_SUM_OF_EVEN_POWERS:
        return _solve_sum_of_powers(eq, eq.total_degree, None)
    if kind in (CUBIC_THUE, BINARY_FORM):
        return _solve_binary_form(eq, param)
    # task DA: no solution modulo a prime power proves that there is none
    if diophantine_quadratic.local_obstruction(eq) is not None:
        return set()
    raise NotImplementedError('No solver has been written for %s.' % kind)


def diop_solve(eq: ExprLike, param: Optional[Symbol] = None) -> set[Solution]:
    """The solutions of ``eq = 0`` by the solver of its type
    (:func:`classify_diop`), without factoring it (as SymPy's
    ``diop_solve``, but always a set of tuples).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diop_solve
    >>> x, y, z, w = symbols('x y z w')
    >>> diop_solve(2*x + 3*y - 5)
    {(3*t_0 - 5, 5 - 2*t_0)}
    >>> diop_solve(4*x + 3*y - 4*z + 5)
    {(t_0, 8*t_0 + 4*t_1 + 5, 7*t_0 + 3*t_1 + 5)}
    >>> sorted(diop_solve(x**2 + y**2 - 5))
    [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diop_solve
    equation = DiophantineEquation(eq)
    if equation.kind is None and equation.dimension != 2:  # task DB: two unknowns go to _solve
        raise NotImplementedError('This equation is not yet recognized or else has not been simplified '
                                  'sufficiently to put it in a form recognized by diop_classify().')
    return _solve(equation, param if param is not None else Symbol('t', integer=True))


# ---------------------------------------------------------------------------
# diophantine

def permute_signs(t: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """The tuples with the signs of the nonzero entries of ``t`` changed in
    every way.

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import permute_signs
    >>> list(permute_signs((0, 1, 2)))
    [(0, 1, 2), (0, -1, 2), (0, 1, -2), (0, -1, -2)]
    """
    nonzero = [i for i, v in enumerate(t) if v]
    for signs in product((1, -1), repeat=len(nonzero)):
        values = list(t)
        for i, s in zip(nonzero, reversed(signs)):
            values[i] = s*values[i]
        yield tuple(values)


def signed_permutations(t: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """The permutations of ``t`` with the signs of their nonzero entries
    changed in every way, each tuple once.

    Two permutations which differ only in signs (of ``(1, -1)``: ``(1,
    -1)`` and ``(-1, 1)``) have the same sign changes, so only the first
    one is expanded (sympy/sympy#32079 UI5: ``(1, -1)`` gave 8 tuples, 4
    of them repeated).

    Examples
    ========

    >>> from sympy_extras.solvers.diophantine import signed_permutations
    >>> list(signed_permutations((0, 1)))
    [(0, 1), (0, -1), (1, 0), (-1, 0)]
    >>> list(signed_permutations((1, -1)))
    [(1, -1), (-1, -1), (1, 1), (-1, 1)]
    """
    seen: set[tuple[int, ...]] = set()
    for p in permutations(t):
        magnitudes = tuple(abs(v) for v in p)
        if magnitudes in seen:
            continue
        seen.add(magnitudes)
        yield from permute_signs(p)


def _sign_symmetries(eq: DiophantineEquation) -> list[tuple[int, ...]]:
    """The changes of sign of the unknowns which leave the polynomial
    unchanged: every monomial has an even exponent in the negated
    unknowns."""
    result: list[tuple[int, ...]] = []
    for signs in product((1, -1), repeat=eq.dimension):
        if all(sum(e for e, s in zip(m, signs) if s < 0) % 2 == 0 for m in eq.coefficients):
            result.append(signs)
    return result


def _contradicts(value: Expr, symbol: Symbol) -> bool:
    """Whether a value contradicts the assumptions on its unknown."""
    if not isinstance(value, Integer):
        checks = [(symbol.is_positive, value.is_positive), (symbol.is_negative, value.is_negative),
                  (symbol.is_nonnegative, value.is_nonnegative), (symbol.is_nonpositive, value.is_nonpositive)]
        return any(required is True and actual is False for required, actual in checks)
    v = value.p
    return ((symbol.is_positive is True and v <= 0) or (symbol.is_negative is True and v >= 0)
            or (symbol.is_nonnegative is True and v < 0) or (symbol.is_nonpositive is True and v > 0)
            or (symbol.is_zero is True and v != 0) or (symbol.is_nonzero is True and v == 0)
            or (symbol.is_even is True and v % 2 != 0) or (symbol.is_odd is True and v % 2 == 0))


def _merge(var: Sequence[Symbol], var_t: Sequence[Symbol], solution: Solution) -> Optional[Solution]:
    """A solution of a factor in its unknowns ``var_t``, completed with the
    parameters ``n1, n2, ...`` for the other unknowns; ``None`` when a
    value contradicts the assumptions on its unknown."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:merge_solution
    values = iter(solution)
    count = 0
    merged: list[Expr] = []
    for v in var:
        if v in var_t:
            merged.append(next(values))
        else:
            count += 1
            merged.append(_parameter('n%d' % count, var))
    if any(_contradicts(value, symbol) for value, symbol in zip(merged, var)):
        return None
    return tuple(merged)


def _images(equation: DiophantineEquation, solution: Solution) -> list[Solution]:
    """The solution of a factor first, then its other images under the
    changes of sign which leave the factor unchanged and, for a sum of
    like powers, under the signed permutations: solutions of the factor
    too (a family is left alone)."""
    if not all(isinstance(v, Integer) for v in solution):
        return [solution]
    ints = tuple(v.p for v in solution if isinstance(v, Integer))
    if equation.kind in (GENERAL_SUM_OF_SQUARES, GENERAL_SUM_OF_EVEN_POWERS):
        candidates = list(signed_permutations(ints))
    else:
        candidates = [tuple(s*v for s, v in zip(signs, ints)) for signs in _sign_symmetries(equation)]
    seen = {ints}
    images = [solution]
    for c in candidates:
        if c not in seen:
            seen.add(c)
            images.append(tuple(Integer(v) for v in c))
    return images


def _renamed_parameters(solutions: set[Solution], var: Sequence[Symbol]) -> set[Solution]:
    """The solutions of a factor with their parameters renamed (underscores
    appended) where an unknown of the whole equation has the name: the
    solver of the factor only avoids the names of its own unknowns
    (``(d - 1)*(a**2 + b**2 - p**2)`` with ``q`` an unknown, and the cone
    parameter ``q``, as SymPy's sympy/sympy#32025 SD1)."""
    taken = {v.name for v in var}
    parameters = sorted({p for s in solutions for value in s for p in value.free_symbols if isinstance(p, Symbol)},
                        key=default_sort_key)
    clashes = [p for p in parameters if p.name in taken]
    if not clashes:
        return solutions
    names = taken | {p.name for p in parameters}
    mapping: dict[Basic, Basic] = {}
    for p in clashes:
        name = p.name
        while name in names:
            name += '_'
        names.add(name)
        mapping[p] = Symbol(name, integer=True)
    return {tuple(to_expr(value.xreplace(mapping)) for value in s) for s in solutions}


def _keeping_assumptions(solution: Solution, symbols: Sequence[Symbol]) -> Optional[Solution]:
    """A signed permutation of the integer values of a solution which keeps
    the assumptions on the unknowns, or ``None``: position by position the
    first value which leaves a completion possible, the nonnegative ones in
    increasing order before the negative ones (a depth-first search; the
    failed sets of remaining values are remembered, so that it does not
    enumerate the ``n!*2**n`` signed permutations)."""
    if not all(isinstance(v, Integer) for v in solution):
        return None
    remaining: dict[int, int] = {}
    for v in solution:
        if isinstance(v, Integer):
            remaining[abs(v.p)] = remaining.get(abs(v.p), 0) + 1
    chosen: list[int] = []
    failed: set[tuple[tuple[int, int], ...]] = set()

    def search(i: int) -> bool:
        if i == len(symbols):
            return True
        state = tuple(sorted((a, c) for a, c in remaining.items() if c))
        if state in failed:
            return False
        values = [a for a, _ in state]
        for v in values + [-a for a in values if a]:
            if _contradicts(Integer(v), symbols[i]):
                continue
            remaining[abs(v)] -= 1
            chosen.append(v)
            if search(i + 1):
                return True
            chosen.pop()
            remaining[abs(v)] += 1
        failed.add(state)
        return False

    if not search(0):
        return None
    return tuple(Integer(v) for v in chosen)


def _signed_family(equation: DiophantineEquation, solution: Solution, symbols: Sequence[Symbol]
                   ) -> Optional[Solution]:
    """The first image of a family under the changes of sign which leave
    the factor unchanged whose values do not contradict the assumptions on
    the unknowns, or ``None``."""
    for signs in _sign_symmetries(equation):
        image = tuple(v if s > 0 else expand(mul(Integer(-1), v)) for s, v in zip(signs, solution))
        if not any(_contradicts(value, symbol) for value, symbol in zip(image, symbols)):
            return image
    return None


def _numerator_solutions(expr: Expr, var: list[Symbol], param: Symbol, permute: bool) -> set[Solution]:
    """The solutions of the polynomial equation ``expr = 0`` in the
    unknowns ``var``."""
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diophantine
    expr = factor_terms(expr)
    expr = expr.as_independent(*var, as_Add=False)[1]
    if expr.is_number:
        return set()
    whole = DiophantineEquation(expr, var)
    if whole.kind == GENERAL_SUM_OF_SQUARES:
        # factoring such expressions may hang (SymPy)
        terms: list[Expr] = [whole.equation]
    else:
        terms = [f for f, _ in factor_list(whole.equation, *var)[1]]
    sols: set[Solution] = set()
    for base in terms:
        own = [v for v in var if base.has(v)]
        equation = DiophantineEquation(base, own)
        try:
            solutions = _solve(equation, param)
        except NotImplementedError:
            # task DD: a factor without a solver goes to the reduction of diophantine_systems (a bounded set
            # of real solutions, a product of polynomials equal to a constant), which is complete or None
            from sympy_extras.solvers.diophantine_systems import solve_unsupported_equation
            reduced = solve_unsupported_equation(base, own)
            if reduced is None:
                raise
            solutions = reduced
        solutions = _renamed_parameters(solutions, var)
        # with permute, the images of every solution under the symmetries of its factor (SymPy looked at the
        # unfactored equation only, sympy/sympy#32025 SD3); without, a sum of like powers has one representative
        # of each set of signed permutations, replaced by one which keeps the assumptions on the unknowns when it
        # does not (SD4: x odd in x**4 + y**4 = 97 is (3, 2), not the representative (2, 3))
        # SymPy's general Pythagorean family covers the solutions up to a rational factor: a change of sign which
        # keeps the assumptions when the family does not (d < 0 in a**2 + b**2 + c**2 = d**2, as TQ2)
        representatives = equation.kind in (GENERAL_SUM_OF_SQUARES, GENERAL_SUM_OF_EVEN_POWERS)
        for solution in solutions:
            added = False
            for image in _images(equation, solution) if permute else [solution]:
                merged = _merge(var, own, image)
                if merged is not None:
                    sols.add(merged)
                    added = True
            if added:
                continue
            kept: Optional[Solution] = None
            if representatives:
                kept = _keeping_assumptions(solution, own)
            elif equation.kind == GENERAL_PYTHAGOREAN:
                kept = _signed_family(equation, solution, own)
            merged = None if kept is None else _merge(var, own, kept)
            if merged is not None:
                sols.add(merged)
    if not sols and all(c != 0 or sum(m) for m, c in whole.coefficients.items()) and whole.constant == 0:
        null = tuple(ZERO for _ in var)
        if not any(_contradicts(value, symbol) for value, symbol in zip(null, var)):
            sols.add(null)
    if not permute:
        return sols
    final: set[Solution] = set()
    for sol in sols:
        # the images under the symmetries of the whole polynomial too; they keep the assumptions on the unknowns
        # (positive ones stay positive, SD5)
        final.update(image for image in _images(whole, sol)
                     if not any(_contradicts(value, symbol) for value, symbol in zip(image, var)))
    return final


def diophantine(eq: Union[ExprLike, Eq], param: Optional[Symbol] = None, syms: Optional[Sequence[Symbol]] = None,
                permute: bool = False) -> set[Solution]:
    """The integer solutions of the polynomial equation ``eq`` (``eq = 0``
    for an expression), a set of tuples of values in the order of the
    unknowns sorted by :func:`~sympy_extras.core.sorting.default_sort_key`,
    or of ``syms``. The families of solutions have integer parameters:
    ``t`` (from ``param``), ``t_0, t_1, ...`` for the linear factors,
    ``n1, n2, ...`` for the unknowns which a factor does not contain, ``k,
    p, q`` for the cones. With ``permute``, the changes of sign under which
    each factor and the whole polynomial are invariant are applied to the
    solutions (every signed permutation for the sums of squares and of even
    powers). The assumptions on the unknowns remove the points which
    contradict them, and the families whose values contradict them for
    every value of the parameters; a sum of like powers is represented by a
    signed permutation which keeps them.

    ``TypeError`` for an equation which is not a polynomial with rational
    coefficients (also a Boolean or an inequality), ``NotImplementedError``
    for a factor of a type without a solver; an equation without unknowns
    has no solution tuples (the empty set). See the module docstring for
    the types and the differences with SymPy.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.diophantine import diophantine
    >>> x, y, z = symbols('x y z', integer=True)
    >>> for s in sorted(diophantine((x - y)*(x**2 + y**2 - 2*z**2)), key=str):
    ...     print(s)
    (-k*p**2 + 2*k*p*q + k*q**2, k*p**2 + 2*k*p*q - k*q**2, k*p**2 + k*q**2)
    (k*p**2 - 2*k*p*q - k*q**2, k*p**2 + 2*k*p*q - k*q**2, k*p**2 + k*q**2)
    (t_0, t_0, n1)
    >>> sorted(diophantine(x**2 + y**2 + x - 6, permute=True))
    [(-3, 0), (-2, -2), (-2, 2), (1, -2), (1, 2), (2, 0)]
    >>> diophantine(x**2 - 2*y**2 - 1) == diophantine(x**2 - 2*y**2 - 1, syms=(x, y))
    True
    >>> from sympy_extras.core import Symbol
    >>> odd = Symbol('x', integer=True, odd=True)
    >>> diophantine(odd**4 + y**4 - 97), sorted(diophantine((x**4 + y**4 - 17)**2, permute=True))[:3]
    ({(3, 2)}, [(-2, -1), (-2, 1), (-1, -2)])
    """
    # PORTED FROM SYMPY: sympy/solvers/diophantine/diophantine.py:diophantine
    parameter = param if param is not None else Symbol('t', integer=True)
    expr = add(eq.lhs, mul(Integer(-1), eq.rhs)) if isinstance(eq, Eq) else to_expr(eq)
    var = sorted(expand(expr).free_symbols, key=default_sort_key)
    if syms is not None:
        order = [s for s in syms if s in var]
        if set(order) != set(var):
            raise ValueError('syms must contain every unknown of the equation: %s' % (var,))
        if order != var:
            position = [var.index(s) for s in order]
            return {tuple(s[i] for i in position) for s in diophantine(expr, parameter, permute=permute)}
    # task DC: an unknown in an exponent (2**x + 3**y = 5**z, x**2 + 7 = 2**n)
    from sympy_extras.solvers.diophantine_exponential import diop_exponential, has_exponential
    if has_exponential(expr, var):
        return diop_exponential(expr, var)
    numerator, denominator = expr.as_numer_denom()
    if numerator.is_number:
        return set()
    if not denominator.is_number:
        good = _numerator_solutions(numerator, var, parameter, permute)
        result: set[Solution] = set()
        for s in good:
            value = expand(to_expr(denominator.subs(dict(zip(var, s)))))
            if value != ZERO:
                result.add(s)
        return result
    try:
        Poly(numerator, *var)
    except BasePolynomialError:
        raise TypeError('Equation should be a polynomial with Rational coefficients.')
    return _numerator_solutions(numerator, var, parameter, permute)
