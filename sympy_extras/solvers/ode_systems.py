"""Systems of ordinary differential equations written as equations, with
SymPy's calling convention: ``solve_ode_system([Eq(x(t).diff(t), y(t)),
Eq(y(t).diff(t), -x(t))], [x(t), y(t)])``.

The equations may have any orders and need not be solved for the
derivatives. The unknown functions and their derivatives are replaced by
the symbols of a jet space, and the system is handled by its structure:

**Linear systems** (linear in the functions and their derivatives, any
coefficients). The highest derivative `f_i^{(m_i)}` of each function in the
system gives the *leading matrix* `L`, `L_{ei}` the coefficient of
`f_i^{(m_i)}` in the equation `e`. While `L` is singular the system is
reduced, each step an equivalence:

* an equation in which a function `f_j` appears without derivatives
  gives `f_j` in terms of the others, which is substituted (with its
  derivatives) into the other equations: the function and the equation
  are removed (the algebraic constraints of a differential-algebraic
  system, ``x' = t*y, y = x``);
* otherwise a vector `v` with `v^T L = 0` combines the equations into one
  of lower order, which replaces the equation of highest order with
  `v_e \\ne 0` (row reduction of the matrix of operators: Beckermann,
  Cheng and Labahn; Abramov and Bronstein for the ranks).

When `L` is invertible the system is solved for the leading derivatives
and written as a first order system `Z' = A Z + b` in the jets below them
(the functions which appear without derivatives are given by the others,
the normal form of a differential-algebraic system of index zero), which
:func:`~sympy_extras.solvers.linear_systems.dsolve_system` solves (cyclic
vectors, the exponential of constant matrices and of matrices commuting
with their antiderivative, block triangular systems, variation of
constants; the cases of the parameters). The eliminated functions follow
from the solution. Linear differential-algebraic systems with constant
coefficients are reduced so as well; a system whose equations are
dependent (an underdetermined system) gives no solution.

**Nonlinear systems** are solved for their leading derivatives (when
they appear linearly with an invertible matrix) and split into the
strongly connected components of the graph of their dependencies,
solved in turn with the solutions of the components before substituted
(a triangular system ``x' = x**2, y' = y + x``):

* a component of one function is a scalar equation, solved by
  :func:`~sympy_extras.solvers.ode.solve_ode`;
* a component which is linear in its functions goes to the linear
  systems above;
* an autonomous planar component ``x' = P(x, y), y' = Q(x, y)`` which
  commutes with the rotations (``x P + y Q`` and ``x Q - y P`` functions of
  ``x**2 + y**2``) is solved in polar coordinates: ``(r**2)' = 2 r
  P(r, 0)``, ``theta' = Q(r, 0)/r``;
* another autonomous planar component has the orbits of the scalar
  equation ``dy/dx = Q/P`` (:func:`~sympy_extras.solvers.ode.solve_ode`, or
  ``dx/dy = P/Q``); an orbit ``y = g(x, C1)`` turns ``x' = P(x, g)`` into a
  quadrature;
* an autonomous polynomial component of ``n`` functions with ``n - 1``
  independent polynomial first integrals (:func:`polynomial_first_integrals`,
  found by undetermined coefficients: the rigid body) is reduced to a
  quadrature by solving the integrals for ``n - 1`` of the functions.

A family whose orbits are found but not the motion along them (the
Lotka–Volterra equations) is given by its first integrals: the relations
``Eq(F(x, y), C1)``.

Every explicit family is checked by substitution (the residuals proved
zero, or zero at sample points), every first integral by its derivative
along the system.

The module works on the objects of the core and imports no SymPy:
:mod:`sympy_extras.solvers.ode_systems_sympy` is its face on SymPy
objects.

References
==========

.. [BCL] B. Beckermann, H. Cheng, G. Labahn, Fraction-free row reduction
   of matrices of Ore polynomials, Journal of Symbolic Computation 41
   (2006).
.. [AbramovBronstein] S. A. Abramov, M. Bronstein, On solutions of linear
   functional systems, ISSAC 2001.
.. [Hairer] E. Hairer, G. Wanner, Solving Ordinary Differential Equations
   II, Springer (1996), chapter VII (the index of differential-algebraic
   equations).
.. [Goriely] A. Goriely, Integrability and Nonintegrability of Dynamical
   Systems, World Scientific (2001), chapter 2 (first integrals,
   polynomial and Darboux).
.. [Arnold] V. I. Arnold, Mathematical Methods of Classical Mechanics,
   Springer (1989), section 28 (the free rigid body: the energy and the
   angular momentum).

Examples
========

>>> from sympy_extras.core import Function, Eq, symbols
>>> from sympy_extras.solvers.ode_systems import solve_ode_system
>>> t = symbols('t')
>>> x, y = Function('x')(t), Function('y')(t)
>>> solve_ode_system([Eq(x.diff(t), y), Eq(y.diff(t), -x)], [x, y])
[[Eq(x(t), C1*cos(t) - C2*sin(t)), Eq(y(t), -C1*sin(t) - C2*cos(t))]]
>>> solve_ode_system([Eq(x.diff(t), x**2), Eq(y.diff(t), y + x)], [x, y])
[[Eq(x(t), 1/(-C1 - t)), Eq(y(t), (C2 - exp(C1)*Ei(-C1 - t))*exp(t))]]
"""
from __future__ import annotations

from random import Random
from typing import Final, Optional, Sequence, Union

from sympy_extras._numeric import reliable_complex
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, diff, expand
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.power import sqrt
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.trigonometric import cos, sin
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify
from sympy_extras._timeout import attempt

from ._names import is_constant_name, names_in
from ._special_values import determinant, ode_order, solves_identically
from .ivp import ConditionsLike

__all__ = ['solve_ode_system', 'polynomial_first_integrals', 'check_ode_system']

#: an equation: ``Eq(lhs, rhs)`` or an expression equal to zero
Equation = Union[Expr, Eq]
#: a family of solutions: ``Eq(f(x), expression)`` for every function, or
#: relations between the functions and the constants
Family = list[Eq]
#: a linear form in the jets: ``(function index, order)`` to coefficient
LinearForm = dict[tuple[int, int], Expr]

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: the default time limit marker (the time limit of the settings)
DEFAULT_TIMEOUT: Final[float] = -1.0
#: the number of families kept while the components are solved in turn
_MAX_FAMILIES: Final[int] = 8
#: the highest degree of the polynomial first integrals looked for
_FIRST_INTEGRAL_DEGREE: Final[int] = 4
#: the share of the time limit given to the quadrature of the motion on an
#: orbit
_QUADRATURE_SHARE: Final[float] = 0.1


def _limit(timeout: Optional[float]) -> Optional[float]:
    return settings.timeout if timeout == DEFAULT_TIMEOUT else timeout


def _expr(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("an expression is expected, got %s" % (e,))
    return e


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    return _expr(e._xreplace_evaluated(rule))


def _normal(e: Expr) -> Expr:
    """``e`` in lowest terms, ``e`` itself when ``cancel`` fails on it."""
    try:
        return cancel(e)
    except (ValueError, TypeError, NotImplementedError, ZeroDivisionError):
        return e


def _sum(terms: Sequence[Expr]) -> Expr:
    total: Expr = _ZERO
    for term in terms:
        total = total + term
    return total


def _is_zero(e: Expr) -> bool:
    """Whether ``e`` is zero: its normal form, or ``simplify`` within the
    time limit for an expression which is not rational."""
    if e == _ZERO:
        return True
    if _normal(e) == _ZERO:
        return True
    simplified = attempt(lambda: simplify(e), settings.timeout, native=True)
    return simplified is not None and simplified == _ZERO


def _tidied(e: Expr) -> Expr:
    simplified = attempt(lambda: simplify(e), settings.timeout, native=True)
    return e if simplified is None else simplified


def _as_zero(equation: Equation) -> Expr:
    if isinstance(equation, Eq):
        return _expr(equation.lhs) - _expr(equation.rhs)
    if not isinstance(equation, Expr):
        raise TypeError("an equation or an expression is expected, got %s" % (equation,))
    return equation


def _functions_of(equations: Sequence[Expr]) -> list[AppliedUndef]:
    found: set[AppliedUndef] = set()
    for e in equations:
        for node in e.atoms(AppliedUndef):
            if isinstance(node, AppliedUndef):
                found.add(node)
    return sorted(found, key=lambda f: f.name)


def _variable(functions: Sequence[AppliedUndef]) -> Symbol:
    variables: set[Basic] = set()
    for f in functions:
        if len(f.args) != 1 or not isinstance(f.args[0], Symbol):
            raise ValueError("the unknown functions must be functions of one symbol, got %s" % (f,))
        variables.add(f.args[0])
    if len(variables) != 1:
        raise ValueError("the unknown functions must be functions of the same symbol")
    x = variables.pop()
    assert isinstance(x, Symbol)
    return x


class _Jets:
    """The jet symbols ``J[i][k]`` standing for ``f_i^(k)``, created as they
    are needed."""

    def __init__(self, functions: Sequence[AppliedUndef], x: Symbol) -> None:
        self.functions: Final[list[AppliedUndef]] = list(functions)
        self.x: Final[Symbol] = x
        self.table: Final[list[list[Symbol]]] = [[] for _ in functions]

    def symbol(self, i: int, k: int) -> Symbol:
        row = self.table[i]
        while len(row) <= k:
            row.append(Dummy('%s_%d' % (self.functions[i].name, len(row))))
        return row[k]

    def all(self) -> list[Symbol]:
        return [s for row in self.table for s in row]

    def into(self, e: Expr) -> Expr:
        """``e`` with the functions and their derivatives as jets
        (``ValueError`` for a derivative which is not one of them)."""
        rule: dict[Basic, Basic] = {}
        for i, f in enumerate(self.functions):
            order = ode_order(e, f)
            for k in range(order, 0, -1):
                rule[diff(f, self.x, k)] = self.symbol(i, k)
            rule[f] = self.symbol(i, 0)
        replaced = _replaced(e, rule)
        if any(replaced.has(f) for f in self.functions):
            raise ValueError("%s is not an expression in the functions and their derivatives" % (e,))
        return replaced

    def out(self, e: Expr) -> Expr:
        rule: dict[Basic, Basic] = {}
        for i, f in enumerate(self.functions):
            for k, s in enumerate(self.table[i]):
                rule[s] = diff(f, self.x, k) if k else f
        return _replaced(e, rule)

    def order(self, e: Expr, i: int) -> int:
        """The highest ``k`` with ``J[i][k]`` in ``e``, ``-1`` for none."""
        free = e.free_symbols
        found = [k for k, s in enumerate(self.table[i]) if s in free]
        return max(found) if found else -1


def _constants(count: int, taken: set[str], start: int = 1) -> list[Symbol]:
    result: list[Symbol] = []
    k = start
    while len(result) < count:
        name = 'C%d' % k
        if name not in taken:
            result.append(Symbol(name))
        k += 1
    return result


# ---------------------------------------------------------------------------
# linear systems

class _LinearEquation:
    """``sum c[(i, k)] f_i^(k) = rhs``."""

    def __init__(self, coefficients: LinearForm, rhs: Expr) -> None:
        self.coefficients: Final[LinearForm] = {key: c for key, c in coefficients.items() if c != _ZERO}
        self.rhs: Final[Expr] = rhs

    def order(self, i: int) -> int:
        orders = [k for (j, k) in self.coefficients if j == i]
        return max(orders) if orders else -1

    def top(self) -> int:
        return max((k for (_, k) in self.coefficients), default=-1)


def _linear_equation(e: Expr, jets: _Jets) -> Optional[_LinearEquation]:
    """The equation ``e = 0`` (in the jets) as a linear form, ``None`` when
    it is not linear in the jets."""
    symbols = jets.all()
    coefficients: LinearForm = {}
    for i, row in enumerate(jets.table):
        for k, s in enumerate(row):
            if not e.has(s):
                continue
            c = _normal(diff(e, s))
            if c.has(*symbols):
                return None
            coefficients[(i, k)] = c
    rest = _replaced(e, {s: _ZERO for s in symbols})
    if rest.has(*symbols):
        return None
    return _LinearEquation(coefficients, _normal(-rest))


def _total_derivative(form: LinearForm, constant: Expr, x: Symbol) -> tuple[LinearForm, Expr]:
    """The derivative of ``sum c f_i^(k) + constant``."""
    result: LinearForm = {}
    for (i, k), c in form.items():
        dc = _normal(c.diff(x))
        if dc != _ZERO:
            result[(i, k)] = _normal(result.get((i, k), _ZERO) + dc)
        result[(i, k + 1)] = _normal(result.get((i, k + 1), _ZERO) + c)
    return result, _normal(constant.diff(x))


def _substituted(equation: _LinearEquation, j: int, form: LinearForm, constant: Expr, x: Symbol
                 ) -> _LinearEquation:
    """``equation`` with ``f_j = form + constant`` substituted (with its
    derivatives)."""
    coefficients: LinearForm = {key: c for key, c in equation.coefficients.items() if key[0] != j}
    rhs = equation.rhs
    derivative, value = dict(form), constant
    for k in range(equation.order(j) + 1):
        c = equation.coefficients.get((j, k), _ZERO)
        if c != _ZERO:
            for key, d in derivative.items():
                coefficients[key] = _normal(coefficients.get(key, _ZERO) + c*d)
            rhs = rhs - c*value
        derivative, value = _total_derivative(derivative, value, x)
    return _LinearEquation(coefficients, _normal(rhs))


class _Eliminated:
    """``f_j = sum c f_i^(k) + constant``, removed from the system."""

    def __init__(self, j: int, form: LinearForm, constant: Expr) -> None:
        self.j: Final[int] = j
        self.form: Final[LinearForm] = form
        self.constant: Final[Expr] = constant


def _algebraic_pick(equations: list[_LinearEquation], alive: list[int]) -> Optional[tuple[int, int]]:
    """An equation and a function which appears in it without derivatives,
    the equation of the lowest order first."""
    order = sorted(range(len(equations)), key=lambda e: equations[e].top())
    for e in order:
        equation = equations[e]
        for j in alive:
            if (j, 0) in equation.coefficients and equation.order(j) == 0:
                return e, j
    return None


def _leading(equations: list[_LinearEquation], alive: list[int]) -> tuple[list[int], list[list[Expr]]]:
    orders = [max(equation.order(i) for equation in equations) for i in alive]
    rows = [[equation.coefficients.get((i, m), _ZERO) for i, m in zip(alive, orders)] for equation in equations]
    return orders, rows


def _nonsingular(rows: list[list[Expr]]) -> bool:
    return not _is_zero(determinant(rows))


def _left_kernel_vector(rows: list[list[Expr]]) -> Optional[list[Expr]]:
    from .linear_ode import _nullspace
    n = len(rows)
    transposed = [[rows[e][i] for e in range(n)] for i in range(len(rows[0]))]
    basis = _nullspace(transposed, n)
    return basis[0] if basis else None


#: the reduction of a linear system: the remaining equations, the
#: remaining functions and the eliminated ones, in the order of elimination
_Reduced = tuple[list[_LinearEquation], list[int], list[_Eliminated]]


def _reduce_linear(equations: list[_LinearEquation], n: int, x: Symbol) -> Optional[_Reduced]:
    """The equations reduced until their leading matrix is invertible;
    ``None`` for an underdetermined or inconsistent system."""
    alive = list(range(n))
    eliminated: list[_Eliminated] = []
    current = list(equations)
    for _ in range(4*(n + sum(e.top() + 1 for e in equations)) + 4):
        if not alive:
            if any(e.coefficients or not _is_zero(e.rhs) for e in current):
                return None
            return current, alive, eliminated
        if len(current) != len(alive) or any(all(e.order(i) < 0 for e in current) for i in alive):
            return None
        _, rows = _leading(current, alive)
        if _nonsingular(rows):
            return current, alive, eliminated
        picked = _algebraic_pick(current, alive)
        if picked is not None:
            e, j = picked
            equation = current[e]
            c = equation.coefficients[(j, 0)]
            form: LinearForm = {key: _normal(-d/c) for key, d in equation.coefficients.items() if key != (j, 0)}
            constant = _normal(equation.rhs/c)
            eliminated.append(_Eliminated(j, form, constant))
            current = [_substituted(other, j, form, constant, x) for k, other in enumerate(current) if k != e]
            alive.remove(j)
            continue
        v = _left_kernel_vector(rows)
        if v is None:
            return None
        candidates = [e for e in range(len(current)) if v[e] != _ZERO]
        r = max(candidates, key=lambda e: (current[e].top(), e))
        coefficients: LinearForm = {}
        rhs = _ZERO
        for e in candidates:
            for key, c in current[e].coefficients.items():
                coefficients[key] = coefficients.get(key, _ZERO) + v[e]*c
            rhs = rhs + v[e]*current[e].rhs
        combined = _LinearEquation({key: _normal(c) for key, c in coefficients.items()}, _normal(rhs))
        if not combined.coefficients:
            # dependent equations, or inconsistent ones
            return None
        current = [combined if e == r else current[e] for e in range(len(current))]
    return None


def _solve_linear(equations: list[_LinearEquation], jets: _Jets, taken: set[str]
                  ) -> Optional[list[Expr]]:
    """The general solution of a linear system: an expression for each
    function in the constants ``C1, C2, ...``; ``None`` when it is not
    found."""
    from .linear_ode import _inverse
    from .linear_systems import dsolve_system
    x = jets.x
    n = len(jets.functions)
    reduced = _reduce_linear(equations, n, x)
    if reduced is None:
        return None
    current, alive, eliminated = reduced
    solution: dict[int, Expr] = {}
    if alive:
        orders, rows = _leading(current, alive)
        inverse = _inverse(rows)
        if inverse is None:
            try:
                inverse = [list(r) for r in _rows(ExprMatrix.from_rows(rows).inv())]
            except (ValueError, ZeroDivisionError):
                return None
        # the state: the jets below the leading ones
        state: list[tuple[int, int]] = [(i, k) for i, m in zip(alive, orders) for k in range(m)]
        position = {key: p for p, key in enumerate(state)}
        N = len(state)
        # the leading jets: sum_e inverse[i][e] (rhs_e - lower terms of e)
        leading: dict[int, tuple[LinearForm, Expr]] = {}
        for a, i in enumerate(alive):
            form: LinearForm = {}
            constant = _ZERO
            for e, equation in enumerate(current):
                w = inverse[a][e]
                if w == _ZERO:
                    continue
                constant = constant + w*equation.rhs
                for key, c in equation.coefficients.items():
                    if key[1] == orders[alive.index(key[0])]:
                        continue
                    form[key] = form.get(key, _ZERO) - w*c
            leading[i] = ({key: _normal(c) for key, c in form.items() if _normal(c) != _ZERO}, _normal(constant))
        components: dict[tuple[int, int], Expr] = {}
        if N:
            A = [[_ZERO]*N for _ in range(N)]
            b = [_ZERO]*N
            for (i, k), p in position.items():
                if (i, k + 1) in position:
                    A[p][position[(i, k + 1)]] = _ONE
                    continue
                form, constant = leading[i]
                for key, c in form.items():
                    if key not in position:
                        return None
                    A[p][position[key]] = c
                b[p] = constant
            rhs = None if all(e == _ZERO for e in b) else ExprMatrix.column(b)
            S = dsolve_system(ExprMatrix.from_rows(A), x, rhs)
            if S.complete is not True:
                return None
            general = S.general_solution(_constants(N, taken))
            for key, p in position.items():
                components[key] = general[p, 0]
        for i, m in zip(alive, orders):
            if m:
                solution[i] = components[(i, 0)]
        for i, m in zip(alive, orders):
            if not m:
                form, constant = leading[i]
                value = constant
                for (j, k), c in form.items():
                    value = value + c*(components[(j, k)] if (j, k) in components else _derivative(solution[j], x, k))
                solution[i] = value
    for removed in reversed(eliminated):
        value = removed.constant
        for (j, k), c in removed.form.items():
            if j not in solution:
                return None
            value = value + c*_derivative(solution[j], x, k)
        solution[removed.j] = _tidied(value)
    if len(solution) != n:
        return None
    return [solution[i] for i in range(n)]


def _rows(M: ExprMatrix) -> list[tuple[Expr, ...]]:
    return [M.row(i) for i in range(M.rows)]


def _derivative(e: Expr, x: Symbol, k: int) -> Expr:
    return e.diff(x, k) if k else e


# ---------------------------------------------------------------------------
# the normal form of a nonlinear system

def _normal_form(equations: list[Expr], jets: _Jets) -> Optional[list[tuple[int, Expr]]]:
    """``f_i^(m_i) = rhs_i`` for each function, the equations being linear
    in the leading jets with an invertible matrix; ``None`` otherwise."""
    from .linear_ode import _inverse
    n = len(jets.functions)
    orders = [max(jets.order(e, i) for e in equations) for i in range(n)]
    if any(m < 0 for m in orders):
        return None
    leading = [jets.symbol(i, m) for i, m in enumerate(orders)]
    rows: list[list[Expr]] = []
    rest: list[Expr] = []
    for e in equations:
        row = [_normal(diff(e, s)) for s in leading]
        if any(c.has(*leading) for c in row):
            return None
        remainder = _replaced(e, {s: _ZERO for s in leading})
        if remainder.has(*leading):
            return None
        rows.append(row)
        rest.append(remainder)
    inverse = _inverse(rows)
    if inverse is None:
        try:
            inverse = [list(r) for r in _rows(ExprMatrix.from_rows(rows).inv())]
        except (ValueError, ZeroDivisionError):
            return None
    return [(m, _normal(_sum([-inverse[i][e]*rest[e] for e in range(n) if inverse[i][e] != _ZERO])))
            for i, m in enumerate(orders)]


def _components(successors: list[set[int]]) -> list[list[int]]:
    """The strongly connected components, each after those it depends on."""
    from .linear_systems import _components as components
    return components([sorted(s) for s in successors])


# ---------------------------------------------------------------------------
# first integrals

def polynomial_first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], degree: int
                               ) -> list[Expr]:
    """A basis of the polynomial first integrals ``F`` of degree at most
    ``degree`` (without constant term) of the autonomous system
    ``variables' = field``: ``sum_i field_i dF/dvariables_i = 0``, a linear
    system for the coefficients of ``F`` (undetermined coefficients over
    the field of the parameters).

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.ode_systems import polynomial_first_integrals
    >>> x, y, z = symbols('x y z')
    >>> polynomial_first_integrals([y*z, -x*z, -2*x*y], [x, y, z], 2)
    [x**2 + y**2, 2*x**2 + z**2]
    """
    from .linear_ode import _nullspace
    monomials: list[Expr] = []
    for total in range(1, degree + 1):
        for exponents in _exponents(len(variables), total):
            monomial = _ONE
            for v, e in zip(variables, exponents):
                monomial = monomial*v**e
            monomials.append(monomial)
    unknowns = [Dummy('c%d' % k) for k in range(len(monomials))]
    F = _sum([c*m for c, m in zip(unknowns, monomials)])
    flow = expand(_sum([diff(F, v)*f for v, f in zip(variables, field)]))
    numerator, _ = _normal(flow).as_numer_denom()
    try:
        terms = Poly(numerator, *variables).terms()
    except (ValueError, TypeError, NotImplementedError):
        return []
    rows: list[list[Expr]] = []
    for _, coefficient in terms:
        rows.append([_normal(diff(coefficient, c)) for c in unknowns])
    basis = _nullspace(rows, len(unknowns))
    integrals: list[Expr] = []
    for vector in basis:
        integral = _normal(_sum([v*m for v, m in zip(vector, monomials)]))
        numerator, _ = integral.as_numer_denom()
        integrals.append(_collected(_primitive(expand(numerator), variables), variables))
    return _independent(integrals, variables)


def _collected(p: Expr, variables: Sequence[Symbol]) -> Expr:
    """``p`` as a sum of monomials in ``variables`` with factored
    coefficients (``a*(a - c)*x**2``)."""
    from sympy_extras.polys.polytools import factor
    try:
        terms = Poly(p, *variables).terms()
    except (ValueError, TypeError, NotImplementedError):
        return p
    total: Expr = _ZERO
    for exponents, coefficient in terms:
        monomial = _ONE
        for v, e in zip(variables, exponents):
            monomial = monomial*v**e
        total = total + factor(coefficient)*monomial
    return total


def _exponents(n: int, total: int) -> list[tuple[int, ...]]:
    """The exponent vectors of ``n`` variables of the given total degree,
    the first variable's exponent highest first."""
    if n == 1:
        return [(total,)]
    return [(first,) + rest for first in range(total, -1, -1) for rest in _exponents(n - 1, total - first)]


def _primitive(p: Expr, variables: Sequence[Symbol]) -> Expr:
    """``p`` without the content of its rational coefficients, its leading
    coefficient positive."""
    try:
        poly = Poly(p, *variables)
    except (ValueError, TypeError, NotImplementedError):
        return p
    if not all(isinstance(c, Rational) for c in poly.coeffs()):
        return p
    _, primitive = poly.primitive()
    leading = primitive.coeffs()[0]
    result = primitive.as_expr()
    return -result if isinstance(leading, Rational) and leading < 0 else result


def _independent(integrals: list[Expr], variables: Sequence[Symbol]) -> list[Expr]:
    """The integrals whose gradients are independent at a sample point
    (functionally independent ones), greedily."""
    generator = Random(7)
    point: dict[Basic, Basic] = {v: Rational(generator.randint(2, 30), generator.randint(31, 60)) for v in variables}
    others: set[Symbol] = set()
    for F in integrals:
        others |= {s for s in F.free_symbols if isinstance(s, Symbol) and s not in variables}
    for s in sorted(others, key=lambda s: s.name):
        point[s] = Rational(generator.randint(61, 90), generator.randint(91, 120))
    kept: list[Expr] = []
    gradients: list[list[Expr]] = []
    for F in integrals:
        gradient = [_replaced(diff(F, v), point) for v in variables]
        candidate = gradients + [gradient]
        if ExprMatrix.from_rows(candidate).rank() == len(candidate):
            kept.append(F)
            gradients.append(gradient)
    return kept


# ---------------------------------------------------------------------------
# the solver

class _Problem:
    """A system in the jets with its time limit."""

    def __init__(self, equations: list[Expr], jets: _Jets, timeout: Optional[float], taken: set[str]) -> None:
        self.equations: Final[list[Expr]] = equations
        self.jets: Final[_Jets] = jets
        self.timeout: Final[Optional[float]] = timeout
        self.taken: Final[set[str]] = taken


def solve_ode_system(equations: Sequence[Equation], functions: Optional[Sequence[AppliedUndef]] = None,
                     timeout: Optional[float] = DEFAULT_TIMEOUT, special_values: bool = True,
                     ics: Optional[ConditionsLike] = None) -> list[Family]:
    """The solutions of a system of ordinary differential equations, given
    as equations with SymPy's calling convention (``dsolve(equations,
    functions)``): ``Eq`` or expressions equal to zero, in the
    ``functions`` (all of them when ``None``) of one variable and their
    derivatives of any order.

    The result is a list of families. A family is a list with an ``Eq(f(x),
    expression)`` for each function, in the order of ``functions``, with
    the constants ``C1, C2, ...``; or, when the solutions are found only
    implicitly, a list of relations ``Eq(F, G)`` between the variable, the
    functions and the constants (first integrals ``Eq(F(x, y), C1)``, with
    the quadrature giving the motion along the orbits when it is found).
    Several families are explicit branches (``y = +-sqrt(...)``). An empty
    list: no solution was found, or the equations are dependent (some
    function is free: ``x'' + y' = 0, x' + y = 0``). SymPy's ``dsolve`` returns one family as
    a list of equations and several as a list of lists; here the result is
    always a list of families.

    With ``special_values``, an explicit family of a system with parameters
    gets ``Piecewise`` cases at the isolated values of the parameters where
    it is undefined or no longer general (the system solved again there
    and checked; see :mod:`sympy_extras.solvers._special_values`).

    ``ics`` gives initial or boundary conditions as SymPy's ``dsolve``
    takes them, ``{x(0): 1, y(t).diff(t).subs(t, 0): 0}``: the members of
    the families which satisfy them are returned, with the cases of the
    parameters, by :func:`~sympy_extras.solvers.ivp.apply_system_conditions`
    (``[]`` when none does; ``NotImplementedError`` when they cannot be
    applied). (sympy/sympy#32046 DY1: SymPy solves for the constants before
    the integrals of the solution are done, and returns functions which
    violate the conditions.)

    ``ValueError`` is raised when the numbers of equations and functions
    differ, or the functions are not of one variable.

    Examples
    ========

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.solvers.ode_systems import solve_ode_system
    >>> t = symbols('t')
    >>> x, y = Function('x')(t), Function('y')(t)
    >>> solve_ode_system([Eq(x.diff(t), x + y), Eq(y.diff(t), y)])
    [[Eq(x(t), C1*exp(t) + C2*t*exp(t)), Eq(y(t), C2*exp(t))]]

    A differential-algebraic system:

    >>> solve_ode_system([Eq(x.diff(t), y), Eq(x, sin(t))], [x, y])
    [[Eq(x(t), sin(t)), Eq(y(t), cos(t))]]

    First integrals of the Lotka–Volterra equations:

    >>> solve_ode_system([Eq(x.diff(t), x - x*y), Eq(y.diff(t), -y + x*y)], [x, y])
    [[Eq(x(t) + y(t) - log(x(t)) - log(y(t)), C1)]]

    Initial conditions:

    >>> from sympy_extras.functions import cos
    >>> solve_ode_system([Eq(x.diff(t), sin(t) - y), Eq(y.diff(t), x + cos(2*t))], [x, y],
    ...                  ics={x.func(0): 0, y.func(0): 0})
    [[Eq(x(t), t*sin(t)/2 - cos(t)/3 + cos(2*t)/3), Eq(y(t), -t*cos(t)/2 + 4*sin(t)*cos(t)/3 + sin(t)/6)]]

    A Hamiltonian system: the orbits, two branches, and the motion along
    them by a quadrature which has no elementary closed form:

    >>> solve_ode_system([Eq(x.diff(t), y), Eq(y.diff(t), -x**3)], [x, y])[0]
    [Eq(y(t), sqrt(2*C1 - x(t)**4/2)), Eq(C2 + t, Integral(sqrt(2)*Derivative(x(t), t)/sqrt(4*C1 - x(t)**4), t))]
    """
    expressions = [_as_zero(e) for e in equations]
    found_functions = list(functions) if functions is not None else _functions_of(expressions)
    if not found_functions:
        raise ValueError("no unknown function")
    if len(expressions) != len(found_functions):
        raise ValueError("%d equations for %d functions" % (len(expressions), len(found_functions)))
    if ics is not None:
        from .ivp import apply_system_conditions
        general = solve_ode_system(expressions, found_functions, timeout, special_values)
        return apply_system_conditions(general, expressions, found_functions, ics, _limit(timeout), special_values)
    x = _variable(found_functions)
    jets = _Jets(found_functions, x)
    in_jets = [jets.into(e) for e in expressions]
    taken = {name for name in names_in(expressions) if is_constant_name(name)} | names_in(expressions)
    problem = _Problem(in_jets, jets, _limit(timeout), taken)
    families = _solve(problem)
    if special_values and len(families) == 1 and _explicit(families[0], found_functions):
        cased = _family_cases(families[0], expressions, found_functions, x, timeout)
        if cased is not None:
            return [cased]
    return families


def _explicit(family: Family, functions: Sequence[AppliedUndef]) -> bool:
    return len(family) == len(functions) and all(
        s.lhs == f and isinstance(s.rhs, Expr) and not any(s.rhs.has(g) for g in functions)
        for s, f in zip(family, functions))


def _solve(problem: _Problem) -> list[Family]:
    jets = problem.jets
    functions = jets.functions
    linear = [_linear_equation(e, jets) for e in problem.equations]
    if all(equation is not None for equation in linear):
        forms = [equation for equation in linear if equation is not None]
        solution = attempt(lambda: _solve_linear(forms, jets, problem.taken), problem.timeout, native=True)
        if solution is not None:
            family = [Eq(f, e) for f, e in zip(functions, solution)]
            return [family]
    return _solve_nonlinear(problem)


def _solve_nonlinear(problem: _Problem) -> list[Family]:
    jets = problem.jets
    n = len(jets.functions)
    normal = _normal_form(problem.equations, jets)
    if normal is None:
        return []
    orders = [m for m, _ in normal]
    dynamic = [i for i in range(n) if orders[i] > 0]
    algebraic = [i for i in range(n) if orders[i] == 0]
    successors: list[set[int]] = [set() for _ in range(n)]
    for i in dynamic:
        rhs = normal[i][1]
        for j in dynamic:
            if j != i and jets.order(rhs, j) >= 0:
                successors[dynamic.index(i)].add(dynamic.index(j))
    blocks = [[dynamic[k] for k in block] for block in _components(successors[:len(dynamic)])] \
        if dynamic else []
    needed: set[int] = set()
    for block in blocks:
        for i in block:
            needed |= {j for j in dynamic if j not in block and jets.order(normal[i][1], j) >= 0}
    families: list[tuple[dict[int, Expr], list[Eq]]] = [({}, [])]
    for block in blocks:
        following: list[tuple[dict[int, Expr], list[Eq]]] = []
        for known, relations in families:
            if not all(j in known for i in block for j in dynamic
                       if j not in block and jets.order(normal[i][1], j) >= 0):
                continue
            for solved, implicit in _solve_block(problem, normal, block, known):
                if implicit and any(i in needed for i in block):
                    continue
                merged = dict(known)
                merged.update(solved)
                following.append((merged, relations + implicit))
        families = following[:_MAX_FAMILIES]
        if not families:
            return []
    result: list[Family] = []
    for known, relations in families:
        for i in algebraic:
            value = _substituted_jets(normal[i][1], known, jets)
            if value is None:
                break
            known[i] = _tidied(value)
        family: Family = [Eq(f, known[i]) for i, f in enumerate(jets.functions) if i in known]
        family.extend(relations)
        if not relations and len(family) != n:
            continue
        if relations or _verified_family(problem, family):
            result.append(family)
    return result


def _substituted_jets(e: Expr, known: dict[int, Expr], jets: _Jets) -> Optional[Expr]:
    """``e`` with the jets of the solved functions replaced by the
    derivatives of their solutions; ``None`` when a jet is left."""
    rule: dict[Basic, Basic] = {}
    for i, row in enumerate(jets.table):
        if i not in known:
            continue
        for k, s in enumerate(row):
            if e.has(s):
                rule[s] = _derivative(known[i], jets.x, k)
    return _replaced(e, rule)


def _verified_family(problem: _Problem, family: Family) -> bool:
    """Whether the explicit family solves the system, by substitution."""
    jets = problem.jets
    rule: dict[Basic, Basic] = {}
    for i, s in enumerate(family):
        for k, symbol in enumerate(jets.table[i]):
            rule[symbol] = _derivative(_expr(s.rhs), jets.x, k)
    for e in problem.equations:
        residual = _replaced(e, rule).doit()
        if not solves_identically(residual, jets.x):
            return False
    return True


#: the solutions of a block: the explicit ones by function, and the
#: relations of an implicit solution
_BlockSolution = tuple[dict[int, Expr], list[Eq]]


def _solve_block(problem: _Problem, normal: list[tuple[int, Expr]], block: list[int], known: dict[int, Expr]
                 ) -> list[_BlockSolution]:
    """The solutions of the component ``block`` with the solutions
    ``known`` of the components before it substituted, their new
    constants named apart from those of ``known``."""
    rhs: dict[int, Expr] = {}
    for i in block:
        value = _substituted_jets(normal[i][1], known, problem.jets)
        if value is None:
            return []
        rhs[i] = value
    own = names_in(list(rhs.values())) | problem.taken
    used = names_in(list(known.values())) | own
    return [_named_apart(solved, own, used) for solved in _solve_component(problem, normal, block, known, rhs)]


def _named_apart(solved: _BlockSolution, own: set[str], used: set[str]) -> _BlockSolution:
    """The block solution with its constants which are not those of its
    equations (``own``) renamed when another component uses their names."""
    explicit, implicit = solved
    found: set[Symbol] = set()
    for e in list(explicit.values()) + [_expr(r.lhs) - _expr(r.rhs) for r in implicit]:
        found |= {c for c in e.free_symbols if isinstance(c, Symbol) and is_constant_name(c.name)
                  and c.name not in own}
    clashing = sorted([c for c in found if c.name in used], key=lambda c: c.name)
    if not clashing:
        return solved
    taken = used | {c.name for c in found}
    fresh = _constants(len(clashing), taken)
    rule: dict[Basic, Basic] = {c: d for c, d in zip(clashing, fresh)}
    return ({i: _replaced(e, rule) for i, e in explicit.items()},
            [Eq(_replaced(_expr(r.lhs), rule), _replaced(_expr(r.rhs), rule)) for r in implicit])


def _solve_component(problem: _Problem, normal: list[tuple[int, Expr]], block: list[int], known: dict[int, Expr],
                     rhs: dict[int, Expr]) -> list[_BlockSolution]:
    from .ode import solve_ode
    jets = problem.jets
    x = jets.x
    if len(block) == 1:
        i = block[0]
        f = jets.functions[i]
        m = normal[i][0]
        equation = jets.out(jets.symbol(i, m) - rhs[i])
        solutions = solve_ode(equation, f, timeout=problem.timeout, special_values=False)
        found: list[_BlockSolution] = []
        for s in solutions:
            if s.lhs == f and isinstance(s.rhs, Expr) and not s.rhs.has(f):
                found.append(({i: s.rhs}, []))
            else:
                found.append(({}, [s]))
        return found
    # a component of several functions: linear in them, or nonlinear
    equations = [jets.symbol(i, normal[i][0]) - rhs[i] for i in block]
    sub_jets = _Jets([jets.functions[i] for i in block], x)
    rule: dict[Basic, Basic] = {}
    for position, i in enumerate(block):
        for k, jet in enumerate(jets.table[i]):
            rule[jet] = sub_jets.symbol(position, k)
    local = [_replaced(e, rule) for e in equations]
    linear = [_linear_equation(e, sub_jets) for e in local]
    taken = problem.taken | names_in([value for value in known.values()]) | names_in(list(rhs.values()))
    if all(equation is not None for equation in linear):
        forms = [equation for equation in linear if equation is not None]
        solution = _solve_linear(forms, sub_jets, taken)
        if solution is None:
            return []
        return [({i: e for i, e in zip(block, solution)}, [])]
    orders = [normal[i][0] for i in block]
    if any(m != 1 for m in orders):
        return []
    fields = [_replaced(rhs[i], rule) for i in block]
    states = [sub_jets.symbol(position, 0) for position in range(len(block))]
    if any(e.has(x) for e in fields):
        return []
    sub_problem = _Problem(local, sub_jets, problem.timeout, taken)
    if len(block) == 2:
        solved = _planar(sub_problem, fields[0], fields[1], states[0], states[1])
    else:
        solved = _integrable(sub_problem, fields, states)
    return [({block[p]: e for p, e in explicit.items()}, implicit) for explicit, implicit in solved]


# ---------------------------------------------------------------------------
# autonomous components

class _Quadratures:
    """The antiderivatives found (or not) for the motion on the orbits,
    kept so that the branches whose fields differ by their sign (``x' =
    +-sqrt(...)``) integrate once."""

    def __init__(self) -> None:
        self.found: Final[list[tuple[Expr, Optional[Expr]]]] = []

    def antiderivative(self, integrand: Expr, state: Symbol, timeout: Optional[float]) -> Optional[Expr]:
        from sympy_extras.integrals.indefinite import closed_antiderivative
        for known, G in self.found:
            if integrand == known or expand(integrand - known) == _ZERO:
                return G
            if integrand == -known or expand(integrand + known) == _ZERO:
                return None if G is None else -G
        # (a share of the time limit: the motion on the orbits of the rigid
        # body is an elliptic integral, which the integrators look for in
        # vain for minutes)
        seconds = None if timeout is None else _QUADRATURE_SHARE*timeout
        G = attempt(lambda: closed_antiderivative(integrand, state, closed=True, seconds=seconds), seconds,
                    native=True)
        self.found.append((integrand, G))
        return G


def _time_relations(problem: _Problem, position: int, field: Expr, state: Symbol, constant: Symbol,
                    quadratures: _Quadratures) -> list[_BlockSolution]:
    """The motion along an orbit: ``u' = field(u)`` for the function at
    ``position``, by a quadrature ``Integral(1/field, u) = x + constant``,
    inverted when it can be."""
    from ._special_values import _inverted
    jets = problem.jets
    x = jets.x
    f = jets.functions[position]
    if _normal(field) == _ZERO:
        return [({position: constant}, [])]
    integrand = _normal(1/field)
    G = quadratures.antiderivative(integrand, state, problem.timeout)
    if G is None:
        from sympy_extras.integrals.integral import Integral
        derivative = diff(f, x)
        relation = Eq(x + constant, Integral(_replaced(integrand, {state: f})*derivative, x))
        return [({}, [relation])]
    relation = Eq(_replaced(G, {state: f}), x + constant)
    branches = _inverted(relation, f)
    found: list[_BlockSolution] = []
    for branch in branches:
        if solves_identically(_expr(branch.diff(x)) - _replaced(field, {state: branch}), x):
            found.append(({position: branch}, []))
    return found or [({}, [relation])]


def _planar(problem: _Problem, P: Expr, Q: Expr, u: Symbol, v: Symbol) -> list[_BlockSolution]:
    """``u' = P(u, v), v' = Q(u, v)``: by polar coordinates when the field
    commutes with the rotations, otherwise by the orbits ``dv/du = Q/P``."""
    polar = _polar(problem, P, Q, u, v)
    if polar:
        return polar
    found = _orbits(problem, P, Q, u, v, 0)
    if found:
        return found
    return _orbits(problem, Q, P, v, u, 1)


def _polar(problem: _Problem, P: Expr, Q: Expr, u: Symbol, v: Symbol) -> list[_BlockSolution]:
    """The planar field commuting with the rotations ``-v d/du + u d/dv``
    (``P(r cos, r sin)`` and ``Q`` rotated with the point): ``rho = u**2 +
    v**2`` and the angle satisfy ``rho' = 2 sqrt(rho) P(sqrt(rho), 0)`` and
    ``theta' = Q(sqrt(rho), 0)/sqrt(rho)``."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    from .ode import solve_ode
    first = -v*diff(P, u) + u*diff(P, v) + Q
    second = -v*diff(Q, u) + u*diff(Q, v) - P
    if not (_is_zero(first) and _is_zero(second)):
        return []
    jets = problem.jets
    x = jets.x
    rho = Dummy('rho', positive=True)
    radius = sqrt(rho)
    axis: dict[Basic, Basic] = {u: radius, v: _ZERO}
    R = _tidied(2*radius*_replaced(P, axis))
    Theta = _tidied(_replaced(Q, axis)/radius)
    if _is_zero(R) or Theta.has(u, v):
        return []
    r = Function('rho')(x)
    radial = solve_ode(r.diff(x) - _replaced(R, {rho: r}), r, timeout=problem.timeout, special_values=False)
    taken = problem.taken | names_in([R, Theta])
    found: list[_BlockSolution] = []
    for s in radial:
        if s.lhs != r or not isinstance(s.rhs, Expr) or s.rhs.has(r):
            continue
        squared = s.rhs
        taken_here = taken | names_in([squared])
        angle_rate = _tidied(_replaced(Theta, {rho: squared}))
        angle = attempt(lambda: closed_antiderivative(angle_rate, x, closed=True), problem.timeout, native=True)
        if angle is None:
            continue
        constant = _constants(1, taken_here)[0]
        theta = angle + constant
        modulus = sqrt(squared)
        found.append(({0: _tidied(modulus*cos(theta)), 1: _tidied(modulus*sin(theta))}, []))
    return found


def _orbits(problem: _Problem, P: Expr, Q: Expr, u: Symbol, v: Symbol, first: int) -> list[_BlockSolution]:
    """The orbits of ``u' = P, v' = Q`` (``u`` the function at ``first``):
    ``dv/du = Q/P``; an orbit ``v = g(u, C1)`` gives the motion by a
    quadrature, an implicit one is a first integral."""
    from .ode import solve_ode
    from ._special_values import _inverted
    jets = problem.jets
    x = jets.x
    if _is_zero(P):
        return []
    second = 1 - first
    s = Dummy('s')
    g = Function(jets.functions[second].name)(s)
    slope = _tidied(_replaced(Q/P, {u: s, v: g}))
    # (an implicit orbit is a first integral: kept as it is, not made explicit on branches)
    orbits = solve_ode(g.diff(s) - slope, g, timeout=problem.timeout, special_values=False, explicit=False)
    found: list[_BlockSolution] = []
    fu, fv = jets.functions[first], jets.functions[second]
    quadratures = _Quadratures()
    for orbit in orbits:
        branches = _inverted(orbit, g)
        if not branches:
            relation = _constant_form(Eq(_replaced(_expr(orbit.lhs), {g: fv, s: fu}),
                                         _replaced(_expr(orbit.rhs), {g: fv, s: fu})), problem.taken)
            if _first_integral_holds(relation, [fu, fv], [P, Q], [u, v], x):
                found.append(({}, [relation]))
            continue
        for branch in branches:
            taken = problem.taken | names_in([branch])
            constant = _constants(1, taken)[0]
            field = _tidied(_replaced(P, {v: _replaced(branch, {s: u})}))
            local = _Problem(problem.equations, problem.jets, problem.timeout, taken | {constant.name})
            for explicit, implicit in _time_relations(local, first, field, u, constant, quadratures):
                if first in explicit:
                    motion = explicit[first]
                    found.append(({first: motion, second: _tidied(_replaced(branch, {s: motion}))}, []))
                else:
                    found.append(({}, [Eq(fv, _replaced(branch, {s: fu}))] + implicit))
    return found


def _constant_form(relation: Eq, taken: set[str]) -> Eq:
    """``Eq(F, C)`` for a relation ``G = 0`` linear in its one constant
    ``C`` (not one of ``taken``), with a numerical coefficient: the first
    integral ``F`` on the left."""
    R = _expr(relation.lhs) - _expr(relation.rhs)
    constants = [c for c in R.free_symbols if isinstance(c, Symbol) and is_constant_name(c.name)
                 and c.name not in taken]
    if len(constants) != 1:
        return relation
    C = constants[0]
    coefficient = _normal(diff(R, C))
    if not coefficient.is_number or coefficient == _ZERO:
        return relation
    rest = _replaced(R, {C: _ZERO})
    return Eq(_tidied(-rest/coefficient), C)


def _first_integral_holds(relation: Eq, functions: list[AppliedUndef], field: list[Expr], states: list[Symbol],
                          x: Symbol) -> bool:
    """Whether ``lhs - rhs`` of ``relation``, a function of the states and
    a constant alone, is constant along the field."""
    F = _expr(relation.lhs) - _expr(relation.rhs)
    rule: dict[Basic, Basic] = {f: s for f, s in zip(functions, states)}
    G = _replaced(F, rule)
    if G.has(x):
        return False
    flow = _sum([diff(G, s)*e for s, e in zip(states, field)])
    return solves_identically(flow, x)


def _integrable(problem: _Problem, fields: list[Expr], states: list[Symbol]) -> list[_BlockSolution]:
    """An autonomous polynomial system of ``n`` functions with ``n - 1``
    independent polynomial first integrals: the integrals solved for ``n -
    1`` functions in terms of the remaining one, whose motion is a
    quadrature."""
    from .solvers import solve_equation
    jets = problem.jets
    n = len(states)
    if any(e.is_polynomial(*states) is not True for e in fields):
        return []
    integrals: list[Expr] = []
    for degree in range(1, _FIRST_INTEGRAL_DEGREE + 1):
        integrals = polynomial_first_integrals(fields, states, degree)
        if len(integrals) >= n - 1:
            break
    if len(integrals) < n - 1:
        return []
    integrals = integrals[:n - 1]
    constants = _constants(n - 1, problem.taken)
    relations = [Eq(_replaced(F, {s: f for s, f in zip(states, jets.functions)}), c)
                 for F, c in zip(integrals, constants)]
    taken = problem.taken | {c.name for c in constants}
    for free in range(n):
        # each integral solved for one of the other functions in turn
        branches: list[dict[int, Expr]] = [{}]
        remaining = list(range(n - 1))
        others = [k for k in range(n) if k != free]
        progress = True
        while remaining and progress:
            progress = False
            for index in list(remaining):
                for k in others:
                    if any(k in branch for branch in branches):
                        continue
                    F = integrals[index] - constants[index]
                    if not F.has(states[k]):
                        continue
                    extended: list[dict[int, Expr]] = []
                    for branch in branches:
                        value = _replaced(F, {states[j]: e for j, e in branch.items()})
                        if any(value.has(states[j]) for j in others if j != k and j not in branch):
                            extended = []
                            break
                        roots = solve_equation(value, states[k], cases=False)
                        if not roots:
                            extended = []
                            break
                        for root in roots:
                            new = dict(branch)
                            new[k] = root
                            extended.append(new)
                    if extended:
                        branches = extended
                        remaining.remove(index)
                        progress = True
                        break
                if progress:
                    break
        if remaining:
            continue
        found: list[_BlockSolution] = []
        motion_of = jets.functions[free]
        quadratures = _Quadratures()
        for branch in branches[:_MAX_FAMILIES]:
            field = _normal(_replaced(fields[free], {states[j]: e for j, e in branch.items()}))
            if field.has(*[states[j] for j in others]):
                continue
            constant = _constants(1, taken)[0]
            local = _Problem(problem.equations, problem.jets, problem.timeout, taken | {constant.name})
            # the other functions on the branch, in terms of the free one
            orbit = [Eq(jets.functions[j], _replaced(e, {states[free]: motion_of})) for j, e in sorted(branch.items())]
            for explicit, implicit in _time_relations(local, free, field, states[free], constant, quadratures):
                if free in explicit:
                    motion = explicit[free]
                    values = {free: motion}
                    values.update({j: _tidied(_replaced(e, {states[free]: motion})) for j, e in branch.items()})
                    found.append((values, []))
                else:
                    found.append(({}, orbit + implicit))
        if found:
            return found
    return [({}, relations)]


# ---------------------------------------------------------------------------
# the cases of the parameters and the checks

def _family_cases(family: Family, equations: list[Expr], functions: list[AppliedUndef], x: Symbol,
                  timeout: Optional[float]) -> Optional[Family]:
    """The explicit family with its cases at the isolated values of the
    parameters (those the linear solver did not make itself)."""
    from ._special_values import _function_cases, _generic, defined_equation, vector_solution_cases
    components = [_expr(s.rhs) for s in family]
    constants = sorted({c for e in components for c in e.free_symbols
                        if isinstance(c, Symbol) and is_constant_name(c.name)
                        and not any(c in eq.free_symbols for eq in equations)}, key=lambda c: c.name)
    parameters = sorted({s for e in equations for s in e.free_symbols if isinstance(s, Symbol) and s != x},
                        key=lambda s: s.name)
    if not parameters or any(e.has(_PIECEWISE_CLASS) for e in components):
        return None

    def at(point: dict[Symbol, Expr]) -> list[Expr]:
        rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
        return [_replaced(e, rule) for e in equations]

    def defined(point: dict[Symbol, Expr]) -> bool:
        return all(defined_equation(e, x) for e in at(point))

    def solve_at(point: dict[Symbol, Expr]) -> Optional[list[Expr]]:
        there = at(point)
        families = solve_ode_system(there, functions, timeout, False)
        if len(families) != 1 or not _explicit(families[0], functions):
            return None
        values = [_expr(s.rhs) for s in families[0]]
        if check_ode_system(there, families[0], functions) is not True:
            return None
        found = sorted({c for e in values for c in e.free_symbols
                        if isinstance(c, Symbol) and is_constant_name(c.name)}, key=lambda c: c.name)
        if len(found) != len(constants):
            return None
        rename: dict[Basic, Basic] = {c: d for c, d in zip(found, constants)}
        return [_generic(_replaced(e, rename)) for e in values]

    cases = vector_solution_cases(components, constants, parameters, x, solve_at, defined)
    if len(cases) == 1:
        return None
    return [Eq(f, _function_cases([(values[i], condition) for values, condition in cases]))
            for i, f in enumerate(functions)]


def _piecewise_class() -> type[Basic]:
    from sympy_extras.functions.elementary.piecewise import Piecewise
    return Piecewise


_PIECEWISE_CLASS: Final[type[Basic]] = _piecewise_class()


def check_ode_system(equations: Sequence[Equation], family: Family,
                     functions: Optional[Sequence[AppliedUndef]] = None) -> Optional[bool]:
    """Whether the explicit ``family`` (``Eq(f(x), expression)`` for every
    function) solves the system: ``True`` when every residual is proved
    zero or is zero at the sample points, ``False`` when one is not,
    ``None`` for a family which is not explicit.

    ``family`` may hold several families one after the other, each with an
    equation for every function (SymPy's ``dsolve`` flattens the families
    of a nonlinear system so): every one is checked, and the answer is
    ``False`` when one fails, ``None`` when one is not decided. An
    equation not solved for its function (``Eq(2*x(t), ...)``) is solved
    for it when it is linear in it.

    As :func:`~sympy_extras.solvers.ode.check_ode_solution`, ``None`` (not
    ``True``) when a residual vanishes for the positive values of the
    variable only (``f = 2*t*log(t) - 2*t`` for ``f' = log(t**2)``, which
    is wrong for ``t < 0`` by ``2*pi*I``; see ``docs/conventions.md``,
    "Checking the families of a system").

    Examples
    ========

    >>> from sympy_extras.core import Function, Eq, symbols
    >>> from sympy_extras.functions import exp, log
    >>> from sympy_extras.solvers.ode_systems import check_ode_system
    >>> t, C1 = symbols('t C1')
    >>> x, y = Function('x')(t), Function('y')(t)
    >>> system = [Eq(x.diff(t), x), Eq(y.diff(t), x)]
    >>> check_ode_system(system, [Eq(x, C1*exp(t)), Eq(y, C1*exp(t))])
    True
    >>> check_ode_system(system, [Eq(x, C1*exp(t)), Eq(y, exp(t))])
    False

    Two families, the second wrong:

    >>> check_ode_system(system, [Eq(x, C1*exp(t)), Eq(y, C1*exp(t)), Eq(x, C1*exp(t)), Eq(y, exp(t))])
    False

    A solution on the positive axis only:

    >>> print(check_ode_system([Eq(x.diff(t), log(t**2)), Eq(y.diff(t), 1)], [Eq(x, 2*t*log(t) - 2*t), Eq(y, t)]))
    None
    """
    expressions = [_as_zero(e) for e in equations]
    found_functions = list(functions) if functions is not None else _family_functions(family, expressions)
    solved: list[Eq] = []
    for s in family:
        one = _solved_equation(s, found_functions)
        if one is None:
            return None
        solved.append(one)
    families = _split_families(solved, found_functions)
    if families is None:
        return None
    x = _variable(found_functions)
    verdict: Optional[bool] = True
    for one_family in families:
        found = _check_family(expressions, one_family, x)
        if found is False:
            return False
        if found is None:
            verdict = None
    return verdict


def _family_functions(family: Family, expressions: Sequence[Expr]) -> list[AppliedUndef]:
    """The unknown functions of a family, in the order of their equations:
    the left-hand sides, or the function of the system in an equation not
    solved for its function."""
    system = _functions_of(expressions)
    out: list[AppliedUndef] = []
    for s in family:
        candidates = [s.lhs] if isinstance(s.lhs, AppliedUndef) else [f for f in system if s.has(f)]
        if not candidates:
            raise ValueError("%s is not an unknown function" % (s.lhs,))
        for f in candidates:
            if f not in out:
                out.append(f)
    return out


def _solved_equation(s: Eq, functions: Sequence[AppliedUndef]) -> Optional[Eq]:
    """``Eq(f, value)`` for the equation ``s`` of one of the ``functions``:
    ``s`` itself, its sides exchanged, or ``s`` solved for the only function
    in it when it is linear in it (``Eq(2*x(t), ...)``; the bug:
    ``ValueError`` for an equation not solved for its function); ``None``
    otherwise."""
    lhs, rhs = _expr(s.lhs), _expr(s.rhs)
    if lhs in functions and not any(rhs.has(f) for f in functions):
        return Eq(lhs, rhs)
    if rhs in functions and not any(lhs.has(f) for f in functions):
        return Eq(rhs, lhs)
    difference = lhs - rhs
    present = [f for f in functions if difference.has(f)]
    if len(present) != 1:
        return None
    f = present[0]
    if any(isinstance(d, Derivative) and d.has(f) for d in difference.atoms(Derivative)):
        return None
    d = Dummy('f')
    linear = _replaced(difference, {f: d})
    if linear.has(f):
        return None
    a = _normal(diff(linear, d))
    if a == _ZERO or a.has(d):
        return None
    b = _replaced(linear, {d: _ZERO})
    return Eq(f, _normal(-b/a))


def _split_families(solved: list[Eq], functions: Sequence[AppliedUndef]) -> Optional[list[Family]]:
    """The families of a list of solved equations: consecutive blocks with
    an equation for every function (the bug: a list with two families was
    checked by the first equation of each function only); ``None`` when it
    is not made of such blocks."""
    n = len(functions)
    if n == 0 or not solved or len(solved) % n:
        return None
    out: list[Family] = []
    for start in range(0, len(solved), n):
        block = solved[start:start + n]
        by_function: dict[AppliedUndef, Eq] = {}
        for s in block:
            lhs = s.lhs
            if not isinstance(lhs, AppliedUndef) or lhs not in functions or lhs in by_function:
                return None
            by_function[lhs] = s
        out.append([by_function[f] for f in functions])
    return out


def _check_family(expressions: Sequence[Expr], family: Family, x: Symbol) -> Optional[bool]:
    """The verdict of :func:`check_ode_system` on one explicit family."""
    positive_only = False
    for e in expressions:
        residual = e
        for s in family:
            residual = _expr(residual.subs(s.lhs, s.rhs))
        residual = residual.doit()
        if not solves_identically(residual, x):
            return False
        if not positive_only and _nonzero_for_negative(residual, x):
            positive_only = True
    return None if positive_only else True


#: the sample points of the negative axis at which a residual is evaluated
_NEGATIVE_SAMPLES: Final[int] = 4


def _nonzero_for_negative(residual: Expr, x: Symbol) -> bool:
    """Whether the residual (proved zero, or zero at the samples of the
    positive axis) has a reliable nonzero value at a negative ``x`` (the
    other symbols positive). (The bug: ``f = 2*t*log(t) - 2*t`` was said
    to solve ``f' = log(t**2)``, which it does for ``t > 0`` only.)"""
    if not settings.numerical_checks or x.is_nonnegative is True or residual == _ZERO:
        return False
    terms = list(residual.args) if isinstance(residual, Add) else [residual]
    symbols = sorted((s for s in residual.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)
    if x not in symbols:
        return False
    rng = Random(str(residual))
    for _ in range(_NEGATIVE_SAMPLES):
        point: dict[Symbol, Expr] = {s: Rational(rng.randint(3, 19), 4)*(-1 if s == x else 1) for s in symbols}
        try:
            r = reliable_complex(residual, 30, point)
            sizes = [reliable_complex(_expr(term), 30, point) for term in terms]
        except (ArithmeticError, ValueError, TypeError, NotImplementedError, RecursionError):
            continue
        if r is None or any(z is None for z in sizes):
            continue
        if abs(r) > 1e-12*max([1.0] + [abs(z) for z in sizes if z is not None]):
            return True
    return False


def _function(e: Basic) -> AppliedUndef:
    if not isinstance(e, AppliedUndef):
        raise ValueError("%s is not an unknown function" % (e,))
    return e
