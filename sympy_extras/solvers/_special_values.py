"""The isolated values of the parameters at which the general solution of
an ordinary differential equation fails.

A general solution found for generic values of the parameters of an ODE
fails at isolated values of them in two ways (see
:mod:`sympy_extras._special_values` for the mechanism shared with the
integrals and the sums; the points are real, and, with
``settings.complex_special_values``, the exact complex roots of linear and
quadratic factors for a parameter not known to be real: ``y'' + (a**2 +
1)*y = 0`` at ``a = I`` and ``a = -I``, where the general solution is ``C1 +
C2*x``, docs/conventions.md, *Complex isolated values of the parameters*):

* **it is undefined there**: ``y' - k*y = exp(x)`` has the general
  solution ``C1*exp(k*x) - exp(x)/(k - 1)``, which divides by zero at
  ``k = 1`` (resonance: the right-hand side solves the homogeneous
  equation, and the solution there is ``(C1 + x)*exp(x)``). These
  points are the zeros of the denominators, found as for the integrals;
* **it is defined there but is no longer general**: ``y'' - (a + b)*y' +
  a*b*y = 0`` has the fundamental system ``exp(a*x), exp(b*x)``, which
  collapses to one function at ``a = b`` (a repeated characteristic
  root), where the solutions are ``(C1 + C2*x)*exp(b*x)``; nothing is
  divided by zero. The family ``y(x, C1, ..., Cm)`` is a general solution
  of the order ``m`` part of the equation as long as the Jacobian
  determinant of ``(y, y', ..., y^(m-1))`` with respect to ``(C1, ...,
  Cm)`` does not vanish identically: for a solution linear in the
  constants it is the Wronskian of the fundamental system, which for
  constant coefficients is a product of the differences of the
  characteristic roots (the square root of the discriminant), and for an
  Euler equation the same for the indicial roots. Its factors free of
  the variable and of the constants give the points, and a point is
  kept when the family taken there is the degenerate one. Computing it
  from the returned solution rather than from a characteristic
  polynomial covers every solver alike, the equations with variable
  coefficients and the nonlinear ones (the Riccati solution ``-(u1' +
  C1*u2')/(a*(u1 + C1*u2))`` loses its constant where ``u1, u2`` become
  dependent).

At each point kept the equation is **solved again** with the point
substituted, by the same solver (which gives the cases of the equation at
the point in turn), and the solution there is **checked** before it is
listed: it must satisfy the equation at the point (the residual
simplified to zero, or zero at two sample points by
:func:`~sympy_extras._numeric.reliable_value`), carry the same constants
and be general (its Jacobian determinant not zero at a sample point).
A point where the equation is not defined (``nan``, ``zoo``, ``0**e``)
or where its order drops (``k*y'' + y = 0`` at ``k = 0``, a singular
perturbation whose solutions are no specialisation of the general
family) gets no case, and neither does a point whose solution is not
found or not checked within the budget of
:mod:`sympy_extras._special_values` (a tenth of the time limit).

The module works on the objects of the core and imports no SymPy:
:mod:`sympy_extras.solvers._special_values_sympy` is its face on SymPy
objects. The candidate points and their bookkeeping are those of the
native :func:`sympy_extras._special_values.with_special_values`; the
joined conditions are simplified by the native port of SymPy's
``simplify_logic`` (:func:`sympy_extras.logic.boolalg.simplify_logic`).
:func:`ode_order`, the determinants of the Jacobians and the
simplification SymPy applies to them (:func:`dotprodsimp`) are ported
from SymPy (``sympy.solvers.deutils``, ``sympy.matrices.determinant``,
``sympy.simplify.simplify``).

Examples
========

>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.functions import exp
>>> from sympy_extras.solvers._special_values import general_solution_cases
>>> x, k, C1 = symbols('x k C1')
>>> y = Function('y')(x)
>>> equation = y.diff(x) - k*y - exp(x)
>>> general_solution_cases(C1*exp(k*x) - exp(x)/(k - 1), equation, y,
...                        lambda e: C1*exp(x) + x*exp(x))
Piecewise((C1*exp(x) + x*exp(x), Eq(k, 1)), (C1*exp(k*x) - exp(x)/(k - 1), True))
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/deutils.py, sympy/matrices/determinant.py,
#     sympy/simplify/simplify.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: ode_order, the determinant (explicit formulas up to order 3 with
# dotprodsimp, Berkowitz's algorithm beyond) on the typed core, strict typing.
# ---------------------------------------------------------------------
from __future__ import annotations

from itertools import combinations
from typing import Callable, Optional, Sequence

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, expand
from sympy_extras.core.mul import Mul
from sympy_extras.core.logic import Boolean, BooleanTrue, or_, true
from sympy_extras.core.numbers import Float, Integer, Rational, nan, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.complexes import abs_
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise, piecewise_fold
from sympy_extras.functions.special.delta_functions import DiracDelta
from sympy_extras.polys.polytools import cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.simplify import simplify
from sympy_extras._special_values import algebraic_value, replaced_at_point, with_special_values
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings
from sympy_extras.assumptions.ask import Assumptions

__all__ = ['general_solution_cases', 'basis_cases', 'solution_jacobian', 'explicit_solution', 'solution_cases',
           'as_zero', 'explicit_solutions', 'ode_order', 'determinant', 'dotprodsimp', 'defined_equation', 'Point',
           'SolveAt', 'BasisAt',
           'VectorAt', 'vector_solution_cases', 'solves_identically', 'nonsingular_at_samples']

#: the values of some parameters, ``{a: b, b: 0}``
Point = dict[Symbol, Expr]
#: the general solution of an equation (with a point substituted), or
#: ``None`` when it is not found
SolveAt = Callable[[Expr], Optional[Expr]]
#: the independent solutions of a linear equation (with a point
#: substituted), or ``None`` when they are not found
BasisAt = Callable[[Expr], Optional[list[Expr]]]

#: the components of the general solution of a system at a point of
#: the parameters (with the cases of the parameters left), or ``None``
#: when it is not found or not checked
VectorAt = Callable[[Point], Optional[list[Expr]]]

#: the most points of the parameters which get cases in the solution of
#: a system
_MAX_SYSTEM_POINTS = 8
#: the share of ``settings.timeout`` given to the cases of the solution of
#: a system (that of a scalar value is a tenth)
_SYSTEM_BUDGET_SHARE = 0.3

#: the seconds given to the symbolic check of a solution at a point
_CHECK_SECONDS = 2.0
#: the most equations in a condition which is simplified
_MAX_LOGIC_ATOMS = 6
#: the digits of the numerical checks
_DIGITS = 30
#: the sample values of the variable and of the constants in the
#: numerical checks (positive, away from the usual singular points)
_SAMPLES: tuple[tuple[Rational, ...], ...] = (
    (Rational(7, 5), Rational(3, 7), Rational(5, 11), Rational(-2, 3), Rational(9, 13)),
    (Rational(23, 9), Rational(-4, 5), Rational(7, 3), Rational(3, 8), Rational(-5, 7)),
)
#: the threshold under which a sample value counts as zero
_NEGLIGIBLE = Rational(1, 10**20)
#: the seconds given to the proof that the residual of a solution at a
#: point vanishes identically
_PROOF_SECONDS = 10.0
#: the digits of the numerical check of a solution which is not proved
_CHECK_DIGITS = 50
#: its sample values of the variable and of the constants: six points in
#: general position (distinct primes in the numerators and denominators,
#: both signs for the constants), away from the usual singular points
_CHECK_SAMPLES: tuple[tuple[Rational, ...], ...] = (
    (Rational(7, 5), Rational(3, 7), Rational(5, 11), Rational(-2, 3), Rational(9, 13)),
    (Rational(23, 9), Rational(-4, 5), Rational(7, 3), Rational(3, 8), Rational(-5, 7)),
    (Rational(31, 17), Rational(13, 19), Rational(-11, 23), Rational(29, 6), Rational(-17, 4)),
    (Rational(47, 13), Rational(-19, 29), Rational(37, 31), Rational(-41, 43), Rational(53, 10)),
    (Rational(59, 37), Rational(61, 53), Rational(-67, 59), Rational(71, 47), Rational(-73, 61)),
    (Rational(83, 19), Rational(-89, 71), Rational(97, 67), Rational(101, 73), Rational(103, 79)),
)


def _variable(f: AppliedUndef) -> Symbol:
    x = f.args[0]
    if not isinstance(x, Symbol):
        raise ValueError("the function must depend on a symbol")
    return x


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, evaluated (SymPy's
    ``xreplace``)."""
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _symbols(e: Basic) -> set[Symbol]:
    return {s for s in e.free_symbols if isinstance(s, Symbol)}


def _sorted(symbols: set[Symbol]) -> list[Symbol]:
    return sorted(symbols, key=lambda s: s.name)


# PORTED FROM SYMPY: sympy/solvers/deutils.py:ode_order
def ode_order(expr: Basic, func: AppliedUndef) -> int:
    """The order of the highest derivative of ``func`` in ``expr``
    (SymPy's ``ode_order``).

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers._special_values import ode_order
    >>> x = Symbol('x')
    >>> f = Function('f')(x)
    >>> ode_order(f.diff(x, 2) + f.diff(x)**3 + f, f), ode_order(x + 1, f)
    (2, 0)
    """
    if not expr.has(func):
        return 0
    if isinstance(expr, Derivative):
        if expr.args[0] == func:
            return len(expr.variables)
        inner = expr.args[0].args
        order = len(expr.variables)
        if inner:
            order += max(ode_order(a, func) for a in inner)
        return order
    return max(ode_order(a, func) for a in expr.args) if expr.args else 0


# PORTED FROM SYMPY: sympy/matrices/determinant.py:_det
def determinant(rows: Sequence[Sequence[Expr]]) -> Expr:
    """The determinant of a square matrix of expressions, as SymPy's
    ``det(method='berkowitz')`` computes it: the explicit formulas up to
    the order 3, Berkowitz's division free algorithm beyond.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers._special_values import determinant
    >>> a, b, c, d = symbols('a b c d')
    >>> determinant([[a, b], [c, d]])
    a*d - b*c
    """
    n = len(rows)
    if any(len(row) != n for row in rows):
        raise ValueError("the matrix is not square")
    if n == 0:
        return Integer(1)
    if n == 1:
        return rows[0][0]
    if n == 2:
        return dotprodsimp(rows[0][0]*rows[1][1] - rows[0][1]*rows[1][0])
    if n == 3:
        return dotprodsimp(rows[0][0]*rows[1][1]*rows[2][2] + rows[0][1]*rows[1][2]*rows[2][0]
                           + rows[0][2]*rows[1][0]*rows[2][1] - rows[0][2]*rows[1][1]*rows[2][0]
                           - rows[0][0]*rows[1][2]*rows[2][1] - rows[0][1]*rows[1][0]*rows[2][2])
    vector = _berkowitz_vector([list(row) for row in rows])
    return vector[-1] if n % 2 == 0 else -vector[-1]


# PORTED FROM SYMPY: sympy/simplify/simplify.py:dotprodsimp
def dotprodsimp(expr: Expr) -> Expr:
    """SymPy's ``dotprodsimp``, the simplification its determinants of
    order 2 and 3 apply to the explicit formula: the products expanded,
    and an expression with 6 operations or more which may be a rational
    function cancelled (its non-algebraic parts replaced by dummies
    first), ``x/(x - 1) - 1/(x - 1)`` put together.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import dotprodsimp
    >>> b, x = symbols('b x')
    >>> dotprodsimp(-b*x*exp(2*b*x) + (b*x*exp(b*x) + exp(b*x))*exp(b*x))
    exp(2*b*x)
    """
    if not isinstance(expr, (Add, Mul, Pow)):
        return expr
    expr = expand(expr, deep=True, power_base=False, power_exp=False, mul=True, log=False, multinomial=True)
    exprops, ratfunc = _count_ops_alg(expr)
    if expr.is_commutative is False:
        # (SymPy replaces the noncommutative functions by commutative dummies: their commutators were 0)
        return expr
    if exprops >= 6:   # SymPy's empirical cutoff for the expensive simplification
        if ratfunc:
            dummies: dict[Basic, Basic] = {}
            expr2 = _nonalgebraic_dummies(expr, dummies)
            if expr2 is expr or _count_ops_alg(expr2)[0] >= 6:
                expr3 = cancel(expr2)
                if expr3 != expr2:
                    restored = expr3.subs([(d, e) for e, d in dummies.items()])
                    if not isinstance(restored, Expr):
                        raise TypeError("%s is not an expression" % (restored,))
                    expr = restored
    elif (exprops == 5 and isinstance(expr, Add) and isinstance(expr.args[0], Mul)
          and isinstance(expr.args[1], Mul) and isinstance(expr.args[0].args[-1], Pow)
          and isinstance(expr.args[1].args[-1], Pow) and expr.args[0].args[-1].exp == -1
          and expr.args[1].args[-1].exp == -1):
        # the very special case x/(x - 1) - 1/(x - 1) = 1
        expr2 = together(expr)
        if _count_ops_alg(expr2)[0] < exprops:
            expr = expr2
    return expr


# PORTED FROM SYMPY: sympy/simplify/simplify.py:dotprodsimp
def _count_ops_alg(expr: Expr) -> tuple[int, bool]:
    """The algebraic operations of ``expr`` without recursion into its
    non-algebraic parts, and whether it may be a rational function which
    ``cancel`` may shorten (negative exponents, non-number fractions)."""
    ops = 0
    pending: list[Expr] = [expr]
    ratfunc = False
    while pending:
        a = pending.pop()
        if isinstance(a, Rational):
            if a != 1:   # -1/3 = NEG + DIV
                ops += int(a.p < 0) + int(a.q != 1)
        elif isinstance(a, Mul):
            m: Expr = a
            if m.could_extract_minus_sign():
                ops += 1
                if m.args[0] == -1:
                    m = m.as_two_terms()[1]
                else:
                    m = -m
            n, d = fraction(m)
            if isinstance(n, Integer):
                ops += 1 + int(n.p < 0)
                pending.append(d)   # won't be -Mul but could be Add
            elif d != 1:
                if not isinstance(d, Integer):
                    pending.append(d)
                    ratfunc = True
                ops += 1
                pending.append(n)   # could be -Mul
            else:
                ops += len(m.args) - 1
                pending.extend(e for e in m.args if isinstance(e, Expr))
        elif isinstance(a, Add):
            count = len(a.args)
            negatives = 0
            for term in a.args:
                if not isinstance(term, Expr):
                    continue
                if term.could_extract_minus_sign():
                    negatives += 1
                    term = -term
                pending.append(term)
            ops += count - int(negatives != count)   # -x - y = NEG + SUB
        elif isinstance(a, Pow):
            ops += 1
            pending.append(a.base)
            if not ratfunc:
                ratfunc = a.exp.is_negative is not False
    return ops, ratfunc


# PORTED FROM SYMPY: sympy/simplify/simplify.py:dotprodsimp
def _nonalgebraic_dummies(expr: Expr, dummies: dict[Basic, Basic]) -> Expr:
    """``expr`` with dummies for its non-algebraic parts, so that
    ``cancel`` does not evaluate them."""
    if not expr.args:
        return expr
    if isinstance(expr, (Add, Mul, Pow)):
        args: Optional[list[Basic]] = None
        for i, a in enumerate(expr.args):
            if not isinstance(a, Expr):
                continue
            c = _nonalgebraic_dummies(a, dummies)
            if c is a:
                continue
            if args is None:
                args = list(expr.args)
            args[i] = c
        if args is None:
            return expr
        rebuilt = expr._evaluated(tuple(args))
        if not isinstance(rebuilt, Expr):
            raise TypeError("%s is not an expression" % (rebuilt,))
        return rebuilt
    if expr not in dummies:
        dummies[expr] = Dummy()
    replaced = dummies[expr]
    if not isinstance(replaced, Expr):
        raise TypeError("%s is not an expression" % (replaced,))
    return replaced


# PORTED FROM SYMPY: sympy/matrices/determinant.py:_berkowitz_vector
def _berkowitz_vector(M: list[list[Expr]]) -> list[Expr]:
    """The coefficients of the characteristic polynomial of ``M`` (the
    last one is ``(-1)**n det M``), by Berkowitz's recursion on the
    trailing principal submatrix."""
    n = len(M)
    if n == 0:
        return [Integer(1)]
    if n == 1:
        return [Integer(1), -M[0][0]]
    a = M[0][0]
    R = M[0][1:]
    C = [row[0] for row in M[1:]]
    A = [row[1:] for row in M[1:]]
    # the first column of the Toeplitz matrix: 1, -a, -R C, -R A C, ...
    diags = [C]
    for _ in range(n - 2):
        previous = diags[-1]
        diags.append([_dot(row, previous) for row in A])
    column: list[Expr] = [Integer(1), -a] + [-_dot(R, d) for d in diags]
    sub = _berkowitz_vector(A)
    # the Toeplitz matrix (n + 1) x n times the vector of the submatrix
    result: list[Expr] = []
    for i in range(n + 1):
        terms = [column[i - j]*sub[j] for j in range(min(i + 1, len(sub)))]
        total: Expr = Integer(0)
        for t in terms:
            total = total + t
        result.append(total)
    return result


def _dot(u: Sequence[Expr], v: Sequence[Expr]) -> Expr:
    total: Expr = Integer(0)
    for a, b in zip(u, v):
        total = total + a*b
    return total


def solution_jacobian(solution: Expr, constants: Sequence[Symbol], x: Symbol) -> Expr:
    """The Jacobian determinant of ``(y, y', ..., y^(m-1))`` with respect
    to the ``m`` ``constants`` for the family ``y = solution``: zero
    identically exactly when the family has fewer than ``m`` essential
    constants (for a solution linear in the constants, the Wronskian of
    the functions multiplying them).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.polys.polytools import factor
    >>> from sympy_extras.solvers._special_values import solution_jacobian
    >>> x, a, b, C1, C2 = symbols('x a b C1 C2')
    >>> factor(solution_jacobian(C1*exp(a*x) + C2*exp(b*x), [C1, C2], x))
    -(a - b)*exp(a*x)*exp(b*x)
    """
    columns = [solution.diff(c) for c in constants]
    rows = [[column.diff(x, i) if i else column for column in columns] for i in range(len(constants))]
    return determinant(rows)


def characteristic_discriminant(equation: Expr, f: AppliedUndef) -> Optional[Expr]:
    """The discriminant of the characteristic polynomial of a linear
    ``equation = 0`` of order two or more with coefficients free of the
    variable (polynomial in the parameters), ``None`` for another
    equation: its zeros are the points where two characteristic roots
    coincide, those where the Wronskian of the fundamental system
    ``exp(r x)`` vanishes, found without that determinant (of the
    Cardano roots of ``y''' + (a - 1)*y' + y = 0`` it took longer than
    the budget of the candidates, and the double root at ``a = 1 -
    3*2**(1/3)/2`` had no case).

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers._special_values import characteristic_discriminant
    >>> x, a = symbols('x a')
    >>> y = Function('y')(x)
    >>> characteristic_discriminant(y.diff(x, 3) + (a - 1)*y.diff(x) + y, y)
    -4*a**3 + 12*a**2 - 12*a - 23
    """
    from .dsolve import linear_coefficients
    x = _variable(f)
    found = linear_coefficients(equation, f)
    if found is None:
        return None
    coefficients, _ = found
    if len(coefficients) < 3 or any(x in _symbols(c) for c in coefficients):
        return None
    m = Dummy('m')
    total: Expr = Integer(0)
    for i, c in enumerate(coefficients):
        total = total + c*m**i
    numerator, _ = fraction(together(total))
    from sympy_extras.polys.polytools import discriminant
    from sympy_extras.polys.polyerrors import BasePolynomialError
    try:
        return expand(discriminant(expand(numerator), m))
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ArithmeticError):
        return None


def constant_coefficient_basis_at(equation: Expr, f: AppliedUndef, point: Point) -> Optional[list[Expr]]:
    """The fundamental system ``x**j*exp(r*x)`` of a homogeneous linear
    ``equation = 0`` with coefficients free of the variable at a
    ``point`` of its parameters which fixes them all, one of its values
    an algebraic number written with a ``CRootOf`` or cosines (an
    :func:`~sympy_extras._special_values.algebraic_value`): the
    characteristic polynomial is factored over the number field of that
    value (``QQ(alpha)``), each factor of degree one or two giving its
    roots (a conjugate pair as ``exp(u*x)*cos(w*x)``, ``exp(u*x)*sin(w*x)``),
    a factor of multiplicity ``k`` the powers ``x**j`` below ``k``.
    ``None`` when the point is of another form or a factor is of a
    higher degree.

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.polys.complexrootof import CRootOf
    >>> from sympy_extras.solvers._special_values import constant_coefficient_basis_at
    >>> x, a = symbols('x a')
    >>> y = Function('y')(x)
    >>> constant_coefficient_basis_at(y.diff(x, 2) + a*y.diff(x) + y, y, {a: CRootOf(a**3 - 3*a - 3, 0)})
    [exp(x*(-CRootOf(a**3 - 3*a - 3, 0)/2 - sqrt(-4 + CRootOf(a**3 - 3*a - 3, 0)**2)/2)), exp(x*(-CRootOf(a**3 - 3*a - 3, 0)/2 + sqrt(-4 + CRootOf(a**3 - 3*a - 3, 0)**2)/2))]
    """
    from fractions import Fraction
    from sympy_extras._special_values import _minimal_coefficients
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.exponential import exp
    from sympy_extras.functions.elementary.trigonometric import cos, sin
    from sympy_extras.polys.densearith import dup_mul, dup_pow
    from sympy_extras.polys.densetools import dup_monic
    from sympy_extras.polys.domains.algebraicfield import AlgebraicField
    from sympy_extras.polys.polyerrors import BasePolynomialError
    from .dsolve import linear_coefficients
    x = _variable(f)
    algebraic = [(p, v) for p, v in point.items() if algebraic_value(v)]
    if len(algebraic) != 1:
        return None
    p, v = algebraic[0]
    plain: dict[Basic, Basic] = {s: w for s, w in point.items() if s != p}
    found = linear_coefficients(_replaced(equation, plain), f)
    if found is None or found[1] != 0:
        return None
    coefficients = found[0]
    if any(_symbols(c) - {p} for c in coefficients):
        return None
    minimal = _minimal_coefficients(v, p)
    if minimal is None or not all(isinstance(c, Rational) for c in minimal.values()):
        return None
    degree = max(minimal)
    lead = minimal[degree]
    monic: list[Fraction] = []
    for k in range(degree, -1, -1):
        c = minimal.get(k, Integer(0))/lead
        if not isinstance(c, Rational):
            return None
        monic.append(Fraction(int(c.p), int(c.q)))
    try:
        K = AlgebraicField(monic, p)
        polynomial = [K.from_expr(expand(c)) for c in reversed(coefficients)]
        _, factors = K.factor_dense(polynomial)
        # (the factorisation checked exactly: the product of the factors is the monic polynomial)
        product: list[list[Fraction]] = [K.one]
        for g, k in factors:
            product = dup_mul(product, dup_pow(g, k, K), K)
        if product != dup_monic(polynomial, K):
            return None
    except (BasePolynomialError, NotImplementedError, ValueError, TypeError, ArithmeticError, ZeroDivisionError):
        return None

    def element(e: list[Fraction]) -> Expr:
        return replaced_at_point(K.to_expr(e), {p: v})

    basis: list[Expr] = []
    for g, k in factors:
        functions: list[Expr]
        if len(g) == 2:
            functions = [exp(-element(g[1])*x)]
        elif len(g) == 3:
            half = -element(g[1])/2
            d = element(K.sub(K.mul(g[1], g[1]), K.mul(K.from_int(4), g[2])))
            sign = reliable_value(d, _CHECK_DIGITS)
            if sign is None or not isinstance(sign, (Float, Rational)) or sign == 0:
                return None
            if sign.is_negative:
                w = sqrt(-d)/2
                functions = [exp(half*x)*cos(w*x), exp(half*x)*sin(w*x)]
            else:
                w = sqrt(d)/2
                functions = [exp((half - w)*x), exp((half + w)*x)]
        else:
            return None
        for j in range(k):
            basis.extend([x**j*u if j else u for u in functions])
    if len(basis) != len(coefficients) - 1:
        return None
    return basis


def _degenerate_parts(constants: Sequence[Symbol], x: Symbol,
                      characteristic: Optional[Expr] = None) -> Callable[[Expr], list[Expr]]:
    """The expressions whose zeros are the points where a branch of a
    general solution is not general: the numerator of its Jacobian
    determinant (the denominator only makes it undefined, and its zeros
    are found as such); for an equation with constant coefficients, the
    discriminant of its ``characteristic`` polynomial instead."""
    def parts(branch: Expr) -> list[Expr]:
        present = [c for c in constants if branch.has(c)]
        if len(present) != len(constants) or not constants:
            return []
        if characteristic is not None:
            return [characteristic]
        numerator, _ = fraction(cancel(solution_jacobian(branch, constants, x)))
        return [numerator]
    return parts


def _generic(value: Expr) -> Expr:
    """The generic branch of a value with cases (checked by this module;
    the cases before it were checked when they were made)."""
    if isinstance(value, Piecewise):
        return value.args[-1].expr
    return value


def _values(x: Symbol, symbols: Sequence[Symbol], sample: tuple[Rational, ...]) -> dict[Symbol, Expr]:
    """The sample values of ``x`` and of the other ``symbols`` (the
    constants and the remaining parameters)."""
    values: dict[Symbol, Expr] = {x: sample[0]}
    for i, c in enumerate(symbols):
        values[c] = sample[1 + i % (len(sample) - 1)] + i // (len(sample) - 1)
    return values


def _zero_at_samples(e: Expr, x: Symbol) -> Optional[bool]:
    """Whether ``e`` is zero at the sample points of its symbols: ``True``
    when it is negligible at all of them, ``False`` when it is not at
    one, ``None`` when nothing was checked."""
    from sympy_extras._numeric import reliable_value
    tested = 0
    others = _sorted(_symbols(e) - {x})
    for sample in _SAMPLES:
        number = reliable_value(e, _DIGITS, _values(x, others, sample))
        if number is None:
            continue
        magnitude = abs_(number)
        if not isinstance(magnitude, (Float, Rational)):
            continue
        if isinstance(magnitude > _NEGLIGIBLE, BooleanTrue):
            return False
        tested += 1
    return True if tested == len(_SAMPLES) else None


def contiguous_bessel(e: Expr) -> Expr:
    """``e`` with the Bessel functions ``J``, ``Y``, ``I``, ``K`` of one
    argument whose orders differ by integers written with the two of
    the lowest orders, by the recurrences ``F(nu + 1) = 2*nu/z*F(nu) -
    F(nu - 1)`` of ``J`` and ``Y``, ``I(nu + 1) = I(nu - 1) -
    2*nu/z*I(nu)`` and ``K(nu + 1) = K(nu - 1) + 2*nu/z*K(nu)`` [1]_.
    The derivatives of these functions are written with the orders
    ``nu - 1`` and ``nu + 1``, so that an expression which vanishes by
    Bessel's equation is a rational function of the two which vanishes
    identically.

    .. [1] NIST Digital Library of Mathematical Functions, 10.6.1 and
       10.29.1.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions.special.bessel import besselj
    >>> from sympy_extras.solvers._special_values import contiguous_bessel
    >>> x, nu = symbols('x nu')
    >>> contiguous_bessel(besselj(nu + 2, x) - besselj(nu, x))
    -2*besselj(nu, x) + (2*nu + 2)*besselj(nu + 1, x)/x
    >>> z = x**2*besselj(nu, x).diff(x, 2) + x*besselj(nu, x).diff(x) + (x**2 - nu**2)*besselj(nu, x)
    >>> from sympy_extras.polys.polytools import cancel
    >>> cancel(contiguous_bessel(z))
    0
    """
    from sympy_extras.functions.special.bessel import BesselI, BesselJ, BesselK, BesselY, besseli, besselj, besselk, bessely
    from sympy_extras.core.expr import ExprLike
    families: list[tuple[type[Expr], Callable[[ExprLike, ExprLike], Expr], int, int]] = [
        (BesselJ, besselj, 1, -1), (BesselY, bessely, 1, -1), (BesselI, besseli, -1, 1), (BesselK, besselk, 1, 1)]
    rule: dict[Basic, Basic] = {}
    for family, function, s1, s2 in families:
        groups: list[tuple[Expr, Expr, list[tuple[int, Expr]]]] = []
        for node in sorted(e.atoms(family), key=str):
            if not isinstance(node, Expr) or len(node.args) != 2:
                continue
            order, argument = node.args
            if not isinstance(order, Expr) or not isinstance(argument, Expr):
                continue
            for first, z, members in groups:
                difference = expand(order - first)
                if z == argument and isinstance(difference, Integer):
                    members.append((int(difference.p), node))
                    break
            else:
                groups.append((order, argument, [(0, node)]))
        for first, z, members in groups:
            lowest = min(offset for offset, _ in members)
            highest = max(offset for offset, _ in members)
            if highest - lowest < 2:
                continue
            base = first + lowest
            f0, f1 = function(base, z), function(base + 1, z)
            # F(base + k) = p[k]*F(base) + q[k]*F(base + 1)
            p: list[Expr] = [Integer(1), Integer(0)]
            q: list[Expr] = [Integer(0), Integer(1)]
            for k in range(1, highest - lowest):
                factor = s1*2*(base + k)/z
                p.append(cancel(factor*p[k] + s2*p[k - 1]))
                q.append(cancel(factor*q[k] + s2*q[k - 1]))
            for offset, node in members:
                k = offset - lowest
                if k >= 2:
                    rule[node] = p[k]*f0 + q[k]*f1
    if not rule:
        return e
    return _replaced(e, rule)


def proved_identically_zero(e: Expr, seconds: float = _PROOF_SECONDS) -> bool:
    """Whether ``e`` is proved to vanish identically in its symbols,
    within ``seconds`` (each step a share of them): with the Bessel
    functions of contiguous orders written with two of them
    (:func:`contiguous_bessel`), by the normal form modulo the relations
    of the trigonometric functions, the roots and the exponentials
    (:func:`~sympy_extras.simplify.normalform.normal_form`), of the
    expression and of the expression over one denominator, and by the
    normal form of a rational function of its kernels
    (:func:`~sympy_extras.polys.polytools.cancel`, the kernels taken for
    independent), with the products of exponentials joined
    (``exp(u)*exp(v) = exp(u + v)``) and as they are; by the structure
    theorem for the elementary functions
    (:func:`~sympy_extras.simplify.structure.is_zero`, its ``True``
    only); then by :func:`~sympy_extras.simplify.simplify.simplify`, of
    ``e`` and of ``e`` with its special functions expanded. ``False``
    proves nothing.

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp, log, sin, cos
    >>> from sympy_extras.solvers._special_values import proved_identically_zero
    >>> x, a = symbols('x a')
    >>> proved_identically_zero(sin(x)**2 + cos(x)**2 - 1), proved_identically_zero(exp(a*x)*exp(-a*x) - 1)
    (True, True)
    >>> proved_identically_zero(exp(x) - 1 - x)
    False
    """
    from sympy_extras._timeout import clock
    from sympy_extras.core.function import expand_func
    from sympy_extras.polys.rationaltools import together
    from sympy_extras.simplify.normalform import normal_form
    from sympy_extras.simplify.powsimp import powsimp
    from sympy_extras.simplify.structure import is_zero
    if e == 0:
        return True
    reduced = attempt(lambda: contiguous_bessel(e), seconds/2, native=True)
    if reduced is None:
        reduced = e
    reduced_: Expr = reduced
    # (the share of the seconds each step may take, and the step)
    steps: list[tuple[float, Callable[[], bool]]] = [
        (2/3, lambda: normal_form(reduced_) == 0),
        (1/3, lambda: normal_form(together(reduced_)) == 0),
        (1/2, lambda: cancel(powsimp(reduced_, deep=True, combine='exp')) == 0),
        (1/3, lambda: cancel(reduced_) == 0),
        (1/2, lambda: is_zero(e) is True),
        (1/2, lambda: simplify(e) == 0),
        (1/2, lambda: simplify(expand_func(e)) == 0),
    ]
    # (the clock runs in real seconds, the limits in those of the settings)
    scale = settings.time_scale if settings.time_scale > 0 else 1.0
    started = clock()
    for share, step in steps:
        left = seconds - (clock() - started)/scale
        if left <= 0:
            return False
        if attempt(step, min(left, share*seconds), native=True) is True:
            return True
    return False


def _solves(equation: Expr, f: AppliedUndef, solution: Expr) -> bool:
    """Whether ``f = solution`` satisfies ``equation = 0``: its residual
    proved to vanish identically (:func:`proved_identically_zero`), or,
    where no proof is found, negligible at every sample point of the
    numerical check (:func:`_vanishes_numerically`)."""
    x = _variable(f)
    substituted = equation.subs(f, solution)
    if not isinstance(substituted, Expr):
        return False
    residual = substituted.doit()
    if residual.has(Derivative):
        return False
    if proved_identically_zero(residual):
        return True
    return _vanishes_numerically(residual, x)


def _vanishes_numerically(e: Expr, x: Symbol) -> bool:
    """Whether ``e`` is negligible at every point of
    :data:`_CHECK_SAMPLES`, by the reliable values of
    :mod:`sympy_extras._numeric` with :data:`_CHECK_DIGITS` digits:
    against the size of its terms there (a residual which vanishes is
    lost in their rounding errors, one which does not stands out by many
    orders of magnitude). No proof: an expression which is not zero and
    negligible at all these points in general position would have to
    vanish to ``_CHECK_DIGITS - 10`` digits at each of them. ``False``
    when a point cannot be evaluated: nothing is accepted without all of
    them."""
    from sympy_extras._numeric import reliable_value
    from sympy_extras.core.function import expand
    others = _sorted(_symbols(e) - {x})
    # the terms of the expanded sum: the size to compare with is theirs, and never 1 (a residual of
    # terms of size 1e-45 was negligible beside 1); an expression which is one term cancels nothing,
    # and is accepted only for a value which is exactly zero
    expanded = attempt(lambda: expand(e), _PROOF_SECONDS, native=True)
    if expanded is None:
        expanded = e
    if expanded == 0:
        return True
    e = expanded
    terms = [t for t in (e.args if isinstance(e, Add) else (e,)) if isinstance(t, Expr)]
    for sample in _CHECK_SAMPLES:
        values = _values(x, others, sample)
        number = reliable_value(e, _CHECK_DIGITS, values)
        if number is None:
            return False
        magnitude = abs_(number)
        if not isinstance(magnitude, (Float, Rational)):
            return False
        scale: Expr = Integer(0)
        for term in terms:
            size = reliable_value(term, _CHECK_DIGITS, values)
            if size is None:
                return False
            size = abs_(size)
            if not isinstance(size, (Float, Rational)):
                return False
            if isinstance(size > scale, BooleanTrue):
                scale = size
        if not isinstance(magnitude <= scale*Rational(1, 10**(_CHECK_DIGITS - 10)), BooleanTrue):
            return False
    return True


def _is_general(solution: Expr, constants: Sequence[Symbol], x: Symbol) -> bool:
    """Whether the family has all its constants: its Jacobian determinant
    not zero at a sample point."""
    if not constants:
        return True
    return _zero_at_samples(solution_jacobian(solution, constants, x), x) is False


def defined_equation(equation: Expr, x: Symbol) -> bool:
    """Whether an equation with a point of its parameters substituted is
    still defined as a function of ``x`` (the rule of
    :func:`sympy_extras._special_values.defined_problem`): no ``nan`` or
    ``zoo``, no unevaluated power of ``0``, no ``DiracDelta`` of an
    expression free of ``x``.

    >>> from sympy_extras.core import symbols, Integer
    >>> from sympy_extras.solvers._special_values import defined_equation
    >>> a, b, x = symbols('a b x')
    >>> defined_equation((a**(b*x)/x).subs(a, 0), x), defined_equation((a**(b*x)/x).subs(a, 1), x)
    (False, True)
    """
    if equation.has(nan, zoo):
        return False
    for node in preorder_traversal(equation):
        if isinstance(node, Pow) and node.base.is_zero:
            return False
        if isinstance(node, DiracDelta) and x not in node.args[0].free_symbols:
            return False
    return True


def _nearest_branch(general: Expr, point: Point, branches: Sequence[Expr], x: Symbol) -> Optional[Expr]:
    """The branch, among the explicit ``branches`` of the solution at
    ``point``, nearest to ``general`` at a point next to it (the parameters
    moved by ``10**-6``), at a sample of ``x`` and of the constants; the
    first branch when they cannot be told apart, ``None`` when there is
    none. The case of ``y' = 2*k*x*y + y**3/x`` at ``k = 0`` is the branch
    ``1/sqrt(...)`` of the generic ``1/sqrt(...)``, not ``-1/sqrt(...)``."""
    from sympy_extras._numeric import reliable_value
    if not branches:
        return None
    if len(branches) == 1:
        return branches[0]
    near: dict[Basic, Basic] = {p: v + Rational(1, 10**6) for p, v in point.items()}
    moved = _replaced(general, near)
    sample = _SAMPLES[0]
    symbols = _symbols(moved)
    for branch in branches:
        symbols |= _symbols(branch)
    values = _values(x, _sorted(symbols - {x}), sample)
    reference = reliable_value(moved, _DIGITS, values)
    if reference is None:
        return branches[0]
    best: Optional[Expr] = None
    distance: Optional[Expr] = None
    for branch in branches:
        value = reliable_value(branch, _DIGITS, values)
        if value is None:
            continue
        gap = abs_(value - reference)
        if not isinstance(gap, (Float, Rational)):
            continue
        if distance is None or isinstance(gap < distance, BooleanTrue):
            best, distance = branch, gap
    return best if best is not None else branches[0]


def general_solution_cases(general: Expr, equation: Expr, f: AppliedUndef, solve_at: SolveAt,
                           branches_at: Optional[Callable[[Expr], list[Expr]]] = None,
                           taken: Optional[dict[Expr, dict[Expr, Expr]]] = None) -> Expr:
    """``general``, the general solution of ``equation = 0`` for ``f`` (its
    constants are the symbols not in the equation), with a case for each
    isolated value of the parameters of the equation at which it is
    undefined or not general (see the module documentation); the value
    at a point is ``solve_at`` of the equation with the point
    substituted, checked, and must carry the same constants. When
    ``solve_at`` finds no single solution, ``branches_at`` (if given) gives
    the explicit branches there, and the one nearest to ``general`` next to
    the point is taken; ``taken`` (shared by the branches of one solution)
    records, for the equation at each point, the branch given to each
    general solution, so that another general solution takes another
    branch when there is one left.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import general_solution_cases
    >>> x, a, b, C1, C2 = symbols('x a b C1 C2')
    >>> y = Function('y')(x)
    >>> equation = y.diff(x, 2) - (a + b)*y.diff(x) + a*b*y
    >>> general_solution_cases(C1*exp(a*x) + C2*exp(b*x), equation, y,
    ...                        lambda e: (C1 + C2*x)*exp(b*x))
    Piecewise(((C1 + C2*x)*exp(b*x), Eq(a, b)), (C1*exp(a*x) + C2*exp(b*x), True))
    """
    x = _variable(f)
    parameters = _sorted(_symbols(equation) - {x})
    if not parameters:
        return general
    constants = _sorted(_symbols(general) - _symbols(equation))
    order = ode_order(equation, f)

    characteristic = characteristic_discriminant(equation, f)
    if characteristic is not None and not _symbols(characteristic) & set(parameters):
        characteristic = None

    def defined(point: Point) -> bool:
        at = replaced_at_point(equation, point)
        return defined_equation(at, x) and ode_order(at, f) == order

    def compute(point: Point) -> Optional[Expr]:
        at = replaced_at_point(equation, point)
        value: Optional[Expr] = None
        if characteristic is not None and any(algebraic_value(v) for v in point.values()):
            # (the roots at a point written with a CRootOf, over its number field: the solvers would get the
            # CRootOf in the coefficients; the system is exact, and the numerical check of its residual took
            # longer than the budget)
            basis = constant_coefficient_basis_at(equation, f, point)
            if basis is None or len(basis) != len(constants):
                return None
            total: Expr = Integer(0)
            for c, g in zip(constants, basis):
                total = total + c*g
            return total
        else:
            value = solve_at(at)
        if value is None and branches_at is not None:
            candidates = branches_at(at)
            given = taken.setdefault(at, {}) if taken is not None else {}
            # (the branches -1/sqrt(v) and 1/sqrt(v) of y' = y**3/x + 2*k*x*y both had the case 1/sqrt(...) at
            # k = 0, at the same distance from them: the branch -1/sqrt(...) was missing there)
            left = [b for b in candidates if b not in [v for g, v in given.items() if g != general]]
            value = given.get(general)
            if value is None:
                value = _nearest_branch(general, point, left or candidates, x)
            if value is not None:
                given[general] = value
        if value is None:
            return None
        generic = _generic(value)
        if set(_sorted(_symbols(generic) - _symbols(at))) != set(constants):
            # other constants, or fewer: no specialisation of the family
            return None
        if not _solves(at, f, generic) or not _is_general(generic, constants, x):
            return None
        return value

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        return compute(point)

    return with_special_values(general, parameters, None, at_point, defined,
                               degenerate=_degenerate_parts(constants, x, characteristic),
                               algebraic_points=characteristic is not None)


def basis_cases(basis: list[Expr], equation: Expr, f: AppliedUndef, solve_at: BasisAt) -> list[Expr]:
    """The independent solutions ``basis`` of a homogeneous linear
    ``equation = 0``, each with the cases of :func:`general_solution_cases`
    for the family ``C1*basis[0] + C2*basis[1] + ...``: the ``i``-th
    function becomes ``Piecewise((i-th function at the point, Eq(p,
    v)), ..., (basis[i], True))``, the functions at a point being
    ``solve_at`` of the equation there (as many as in ``basis``).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import basis_cases
    >>> x, a, b = symbols('x a b')
    >>> y = Function('y')(x)
    >>> equation = y.diff(x, 2) - (a + b)*y.diff(x) + a*b*y
    >>> basis_cases([exp(a*x), exp(b*x)], equation, y, lambda e: [exp(b*x), x*exp(b*x)])
    [Piecewise((exp(b*x), Eq(a, b)), (exp(a*x), True)), Piecewise((x*exp(b*x), Eq(a, b)), (exp(b*x), True))]
    """
    if not basis:
        return basis
    constants: list[Symbol] = [Dummy('C%d' % (i + 1)) for i in range(len(basis))]

    def combination(functions: list[Expr]) -> Expr:
        # (the functions at a point may have cases of their own, gathered
        # into one Piecewise of combinations)
        total: Expr = Integer(0)
        for c, g in zip(constants, functions):
            total = total + c*g
        return piecewise_fold(total)

    def combined_at(at: Expr) -> Optional[Expr]:
        functions = solve_at(at)
        if functions is None or len(functions) != len(basis):
            return None
        return combination(functions)

    value = general_solution_cases(combination(basis), equation, f, combined_at)
    if not isinstance(value, Piecewise):
        return basis
    return [_function_cases([(pair.expr.diff(c), pair.cond) for pair in value.args]) for c in constants]


def solves_identically(residual: Expr, x: Symbol) -> bool:
    """Whether the ``residual`` of a solution (the solution substituted
    into its equation, the derivatives done) vanishes: proved to vanish
    identically (:func:`proved_identically_zero`), or, where no proof is
    found, negligible at every sample point (:func:`_vanishes_numerically`).

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import solves_identically
    >>> x, a = symbols('x a')
    >>> solves_identically(exp(a*x).diff(x) - a*exp(a*x), x), solves_identically(exp(x) - 1, x)
    (True, False)
    """
    if residual.has(Derivative):
        return False
    if proved_identically_zero(residual):
        return True
    return _vanishes_numerically(residual, x)


def nonsingular_at_samples(rows: Sequence[Sequence[Expr]], x: Symbol) -> bool:
    """Whether the determinant of the square matrix ``rows`` (a matrix of
    solutions, whose determinant is their Wronskian) is not zero at a
    sample point of ``x`` and of its other symbols.

    >>> from sympy_extras.core import Integer, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import nonsingular_at_samples
    >>> x = symbols('x')
    >>> one, zero = Integer(1), Integer(0)
    >>> nonsingular_at_samples([[one, exp(x)], [zero, exp(x)]], x), nonsingular_at_samples([[one, x], [zero, zero]], x)
    (True, False)
    """
    return _zero_at_samples(determinant(rows), x) is False


def _maximal_minor(rows: list[list[Expr]]) -> Optional[Expr]:
    """A maximal minor of the ``n x r`` matrix ``rows`` (``n >= r``) which
    is not zero identically, the rows taken in order; ``None`` when all
    are."""
    if not rows:
        return None
    r = len(rows[0])
    for chosen in combinations(range(len(rows)), r):
        minor = cancel(determinant([rows[i] for i in chosen]))
        if minor != 0:
            return minor
    return None


def vector_solution_cases(solution: Sequence[Expr], constants: Sequence[Symbol], parameters: Sequence[Symbol],
                          x: Symbol, solve_at: VectorAt, defined: Callable[[Point], bool]
                          ) -> list[tuple[list[Expr], Boolean]]:
    """The general solution of a system of differential equations, the
    components ``solution`` in the ``constants``, with its cases at the
    isolated values of the ``parameters`` where it is undefined or no
    longer general: the Jacobian matrix of the components with respect to
    the constants loses its rank there (for a linear system, the
    fundamental matrix becomes singular: ``[[1, exp(a*x)], [-a, 0]]`` at
    ``a = 0``). The components at a point are ``solve_at`` of it (which
    checks them), at the points where ``defined`` holds. The result is the
    list of the branches, the components and their condition, the cases
    first and the generic solution last (with the condition ``true``).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import vector_solution_cases
    >>> x, a, C1, C2 = symbols('x a C1 C2')
    >>> vector_solution_cases([C1 + C2*exp(a*x), -a*C1], [C1, C2], [a], x,
    ...                       lambda point: [C1 + C2*x, C2], lambda point: True)
    [([C1 + C2*x, C2], Eq(a, 0)), ([C1 + C2*exp(a*x), -C1*a], True)]
    """
    generic = list(solution)
    if not parameters:
        return [(generic, true)]
    markers = [Dummy('z%d' % i) for i in range(len(generic))]

    def encoded(components: Sequence[Expr]) -> Expr:
        total: Expr = Integer(0)
        for z, e in zip(markers, components):
            total = total + z*e
        return piecewise_fold(total)

    def degenerate(branch: Expr) -> list[Expr]:
        components = [branch.diff(z) for z in markers]
        if not constants or any(c not in branch.free_symbols for c in constants):
            return []
        minor = _maximal_minor([[e.diff(c) for c in constants] for e in components])
        if minor is None:
            return []
        numerator, _ = fraction(minor)
        return [numerator]

    def compute(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        found = solve_at(point)
        if found is None or len(found) != len(generic):
            return None
        return encoded(found)

    start = encoded(generic)
    # (more points than for a scalar value: the zeros of the denominators
    # of the particular solution come before those of the Wronskian)
    # (a larger budget too: the problem at a point is a whole system, with
    # the cases of the parameters left, which get half of what is left)
    budget = None if settings.timeout is None else _SYSTEM_BUDGET_SHARE*settings.timeout
    value = with_special_values(start, parameters, None, compute, defined, degenerate=degenerate,
                                max_points=_MAX_SYSTEM_POINTS, budget=budget)
    if value == start or not isinstance(value, Piecewise):
        return [(generic, true)]
    return [([pair.expr.diff(z) for z in markers], pair.cond) for pair in value.args]


def _function_cases(cases: list[tuple[Expr, Boolean]]) -> Expr:
    """The ``Piecewise`` of the cases of one function, the conditions of
    consecutive cases with the same value joined and simplified
    (``Eq(a, 1) & Eq(b, 1)`` followed by ``Eq(a, 1)`` is ``Eq(a, 1)``)."""
    from sympy_extras.logic.boolalg import simplify_logic
    joined: list[tuple[Expr, Boolean]] = []
    for e, condition in cases:
        if joined and joined[-1][0] == e:
            condition = or_(joined[-1][1], condition)
            if not isinstance(condition, BooleanTrue) and len(condition.atoms(Eq)) <= _MAX_LOGIC_ATOMS:
                condition = simplify_logic(condition)
            joined[-1] = (e, condition)
        else:
            joined.append((e, condition))
    return piecewise(*joined)


def as_zero(equation: Basic) -> Expr:
    """The expression which is zero: ``lhs - rhs`` for an ``Eq``.

    >>> from sympy_extras.core import Eq, symbols
    >>> from sympy_extras.solvers._special_values import as_zero
    >>> x = symbols('x')
    >>> as_zero(Eq(x**2, 1))
    x**2 - 1
    """
    if isinstance(equation, Eq):
        return equation.lhs - equation.rhs
    if not isinstance(equation, Expr):
        raise TypeError("%s is not an equation" % (equation,))
    return equation


def explicit_solution(solutions: Sequence[Basic], f: AppliedUndef) -> Optional[Expr]:
    """The right-hand side of the only solution, when there is one and it
    is explicit, ``Eq(f, rhs)`` with ``rhs`` free of ``f``; ``None``
    otherwise (several branches, implicit or parametric solutions get no
    cases).

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import explicit_solution
    >>> x, C1 = symbols('x C1')
    >>> y = Function('y')(x)
    >>> explicit_solution([Eq(y, C1*exp(x))], y), explicit_solution([Eq(y**2, C1 + x)], y)
    (C1*exp(x), None)
    """
    if len(solutions) != 1:
        return None
    solution = solutions[0]
    if isinstance(solution, Eq) and solution.lhs == f and not solution.rhs.has(f):
        return solution.rhs
    return None


def explicit_solutions(solutions: Sequence[Basic], f: AppliedUndef) -> Optional[list[Expr]]:
    """The right-hand sides of the solutions, when there are some and every
    one is explicit, ``Eq(f, rhs)`` with ``rhs`` free of ``f``; ``None``
    otherwise.

    >>> from sympy_extras.core import Function, Eq, symbols, sqrt
    >>> from sympy_extras.solvers._special_values import explicit_solutions
    >>> x, C1 = symbols('x C1')
    >>> y = Function('y')(x)
    >>> explicit_solutions([Eq(y, sqrt(C1 + x)), Eq(y, -sqrt(C1 + x))], y)
    [sqrt(C1 + x), -sqrt(C1 + x)]
    >>> print(explicit_solutions([Eq(y**2, C1 + x)], y))
    None
    """
    found: list[Expr] = []
    for solution in solutions:
        if not isinstance(solution, Eq) or solution.lhs != f or not isinstance(solution.rhs, Expr) \
                or solution.rhs.has(f):
            return None
        found.append(solution.rhs)
    return found or None


def _inverted(solution: Basic, f: AppliedUndef) -> list[Expr]:
    """The explicit branches ``f = g_i`` of a solution: its right-hand side
    when it is explicit, the inversion of an implicit relation ``F = G``
    by elementary steps (``x + log(x - y - 1) = C1`` is ``y = x - 1 -
    exp(C1 - x)``), ``[]`` when it is not inverted so."""
    from .dsolve import _invert
    if not isinstance(solution, Eq) or not isinstance(solution.lhs, Expr) or not isinstance(solution.rhs, Expr):
        return []
    if solution.lhs == f and not solution.rhs.has(f):
        return [solution.rhs]
    relation = solution.lhs - solution.rhs
    if not relation.has(f) or relation.has(Derivative):
        return []
    u = Dummy('y')
    value = _replaced(relation, {f: u})
    if value.has(f):
        return []
    branches = attempt(lambda: _invert(value, u, Integer(0)), _CHECK_SECONDS, native=True)
    if not branches:
        return []
    return [b for b in branches if not b.has(u)]


def solution_cases(solutions: Sequence[Basic], equation: Basic, f: AppliedUndef,
                   solve: Callable[[Expr], Sequence[Basic]]) -> Optional[list[Eq]]:
    """The explicit solutions ``Eq(f, rhs)`` of ``equation``, each with the
    cases of :func:`general_solution_cases` (the branches ``y = +-sqrt(...)``
    each get theirs), the equation at a point solved by ``solve``: its only
    explicit solution, else the branch of its solutions nearest to the
    generic one (an implicit relation there is inverted by elementary
    steps; with several branches or an inverted relation, each candidate
    must be proved by :func:`~sympy_extras.solvers.ode.check_ode_solution`);
    an only implicit solution of a first order equation, ``Eq(F, G)``,
    becomes ``[Eq(relation with cases, 0)]``
    (:func:`implicit_solution_cases`). ``None`` when the solutions are
    neither explicit nor a single implicit one, or nothing changes.

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers._special_values import solution_cases
    >>> x, k, C1 = symbols('x k C1')
    >>> y = Function('y')(x)
    >>> solution_cases([Eq(y, C1*exp(k*x) - exp(x)/(k - 1))], y.diff(x) - k*y - exp(x), y,
    ...                lambda e: [Eq(y, (C1 + x)*exp(x))])
    [Eq(y(x), Piecewise(((C1 + x)*exp(x), Eq(k, 1)), (C1*exp(k*x) - exp(x)/(k - 1), True)))]
    """
    generals = explicit_solutions(solutions, f)
    if generals is None:
        relation = implicit_relation(solutions, f)
        if relation is None:
            return None
        cased = implicit_solution_cases(relation, as_zero(equation), f, solve)
        return None if cased == relation else [Eq(cased, Integer(0))]

    found_at: dict[Expr, Sequence[Basic]] = {}
    branches_found: dict[Expr, list[Expr]] = {}

    def solutions_at(at: Expr) -> Sequence[Basic]:
        if at not in found_at:
            found_at[at] = solve(at)
        return found_at[at]

    def solve_at(at: Expr) -> Optional[Expr]:
        from .ode import check_ode_solution_locally
        value = explicit_solution(solutions_at(at), f)
        if value is not None and len(generals) > 1 and \
                check_ode_solution_locally(at, Eq(f, value), f, _PROOF_SECONDS) is not True:
            # the case of each branch y = +-sqrt(...) is proved
            return None
        return value

    def branches_at(at: Expr) -> list[Expr]:
        # the explicit branches f = g_i of the solution at the point (the
        # separable y' = y**3/x there has y = +-1/sqrt(...)), or those of
        # an implicit relation inverted (y' = x - y has x + log(x - y - 1)
        # = C1 from the first order solvers): the one nearest to the
        # generic solution is the case, each proved to solve the equation
        from .ode import check_ode_solution_locally
        if at in branches_found:
            return branches_found[at]
        candidates: list[Expr] = []
        for solution in solutions_at(at):
            for branch in _inverted(solution, f):
                if branch not in candidates:
                    candidates.append(branch)
        proved = [b for b in candidates if check_ode_solution_locally(at, Eq(f, b), f, _PROOF_SECONDS) is True]
        branches_found[at] = proved
        return proved

    results: list[Eq] = []
    changed = False
    taken: dict[Expr, dict[Expr, Expr]] = {}
    for general in generals:
        value = general_solution_cases(general, as_zero(equation), f, solve_at, branches_at, taken)
        changed = changed or value != general
        results.append(Eq(f, value))
    return results if changed else None


def implicit_relation(solutions: Sequence[Basic], f: AppliedUndef) -> Optional[Expr]:
    """``F - G`` of the only solution, when there is one and it is an
    implicit relation ``Eq(F, G)`` (``f`` in it, not solved for ``f``);
    ``None`` otherwise.

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.solvers._special_values import implicit_relation
    >>> x, C1 = symbols('x C1')
    >>> y = Function('y')(x)
    >>> implicit_relation([Eq(y**2, C1 + x)], y), implicit_relation([Eq(y, C1 + x)], y)
    (-C1 - x + y(x)**2, None)
    """
    if len(solutions) != 1:
        return None
    solution = solutions[0]
    if not isinstance(solution, Eq) or not isinstance(solution.lhs, Expr) or not isinstance(solution.rhs, Expr):
        return None
    if solution.lhs == f and not solution.rhs.has(f):
        return None
    relation = solution.lhs - solution.rhs
    if not relation.has(f) or relation.has(Derivative):
        return None
    return relation


def implicit_solution_cases(relation: Expr, equation: Expr, f: AppliedUndef,
                            solve: Callable[[Expr], Sequence[Basic]]) -> Expr:
    """The implicit general solution ``relation = 0`` of the first order
    ``equation = 0`` (its constants are the symbols not in the equation)
    with a case, first, for each isolated value of the parameters of the
    equation at which the relation is undefined while the equation is
    defined and of the same order (``log(y)/(2*k + 2) + x - C1`` of
    ``y' + (2*k + 2)*y = 0`` at ``k = -1``): the equation there is solved
    by ``solve``, whose only solution, explicit or implicit, or whose
    explicit branches, must carry the same constants and are checked
    (:func:`~sympy_extras.solvers.ode.check_ode_solution` proves them);
    the case is the relation (``y - C1`` for ``f = C1``, the product of
    the ``f - g_i`` for the branches ``f = g_i``).
    The relation itself when it has no such point, or at another order.

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.functions import log
    >>> from sympy_extras.solvers._special_values import implicit_solution_cases
    >>> x, k, C1 = symbols('x k C1')
    >>> y = Function('y')(x)
    >>> implicit_solution_cases(x + log(y)/(k + 1) - C1, y.diff(x) + (k + 1)*y, y, lambda e: [Eq(y, C1)])
    Piecewise((-C1 + y(x), Eq(k, -1)), (-C1 + x + log(y(x))/(k + 1), True))
    """
    from .ode import check_ode_solution_locally
    x = _variable(f)
    parameters = _sorted(_symbols(equation) - {x})
    order = ode_order(equation, f)
    if not parameters or order != 1:
        return relation
    constants = _sorted(_symbols(relation) - _symbols(equation))
    u = Dummy('y')
    to_dummy: dict[Basic, Basic] = {f: u}
    to_function: dict[Basic, Basic] = {u: f}
    value = _replaced(relation, to_dummy)
    if value.has(f):
        return relation

    def defined(point: Point) -> bool:
        at = _replaced(equation, {s: v for s, v in point.items()})
        return defined_equation(at, x) and ode_order(at, f) == order

    def at_point(point: Point, assumptions: Assumptions) -> Optional[Expr]:
        at = _replaced(equation, {s: v for s, v in point.items()})
        found = solve(at)
        if not found:
            return None
        # one solution, or the explicit branches f = g_i (the relation
        # is the product of the f - g_i: y' = x*y**3 has y = +-1/sqrt(...))
        factors: list[Expr] = []
        for solution in found:
            if not isinstance(solution, Eq) or not isinstance(solution.lhs, Expr) or \
                    not isinstance(solution.rhs, Expr):
                return None
            if len(found) > 1 and (solution.lhs != f or solution.rhs.has(f)):
                return None
            local = solution.lhs - solution.rhs
            if not local.has(f) or local.has(Derivative) or local.has(Piecewise):
                return None
            if set(_sorted(_symbols(local) - _symbols(at))) != set(constants):
                return None
            if check_ode_solution_locally(at, solution, f) is not True:
                return None
            factors.append(local)
        product: Expr = Integer(1)
        for local in factors:
            product = product*local
        return _replaced(product, to_dummy)

    cased = with_special_values(value, parameters, None, at_point, defined)
    return _replaced(cased, to_function)
