"""First order linear and quasilinear partial differential equations by
the method of characteristics.

A quasilinear equation

.. math:: \\sum_{i=1}^n a_i(x, u) \\, u_{x_i} = g(x, u)

has the characteristic system `dx_i/ds = a_i`, `du/ds = g` on the space of
`(x_1, \\ldots, x_n, u)`. Its `n` functionally independent first integrals
`\\phi_1, \\ldots, \\phi_n` (functions constant along the characteristics,
`\\sum a_i \\partial_{x_i}\\phi + g \\partial_u \\phi = 0`) give the general
solution `\\Phi(\\phi_1, \\ldots, \\phi_n) = 0` with an arbitrary function
`\\Phi`; when `n - 1` of them are free of `u`, it is solved for `u` and the
solution is explicit, `u = \\psi(x, F(\\phi_1, \\ldots, \\phi_{n-1}))`
(Courant–Hilbert II, ch. II; Zauderer, ch. 2).

The first integrals (:func:`first_integrals`) are found in two ways:

* *along a variable*: a variable `x_k` whose coefficient does not vanish
  parametrizes the characteristics, `dx_j/dx_k = a_j/a_k`; an equation
  whose right side depends on `x_k`, `x_j` and the variables already
  integrated (written by their solutions in terms of `x_k` and the
  constants) is an ordinary differential equation solved by the native
  :func:`~sympy_extras.solvers.dsolve.dsolve`, and its constant, solved
  for, is a first integral (the constants of the earlier ones replaced by
  their integrals);
* *polynomial first integrals*: for a field of rational functions, the
  first integrals which are polynomials of degree at most three are a
  linear space, computed exactly by an ansatz with undetermined
  coefficients (the multipliers of Lagrange's method, as `x + y + u` and
  `x^2 + y^2 + u^2` for `(y - u) u_x + (u - x) u_y = x - y`).

Every first integral is verified by substitution, and the functional
independence of those kept is certified by the rank of their Jacobian at a
rational point (a full rank at one point proves it; a smaller rank only
drops a candidate).

The *Cauchy problem* (:func:`cauchy_problem`), `u = g` on a manifold of
dimension `n - 1` given by a parametrization, takes the general solution
`\\psi = F(\\phi_1, \\ldots, \\phi_{n-1})`: on the data, `w_i =
\\phi_i(\\gamma(s), g(s))` is inverted for the parameters `s` (possible where
the data are not characteristic) and `F(w) = \\psi(\\gamma(s(w)), g(s(w)))`.
The solution is returned only when it is verified, the equation and the
data both by substitution: an inversion which holds on part of the
manifold only (a square root of `s^2`) gives nothing.

The module imports no SymPy: the ordinary differential equations are
solved by the native classical hints of
:func:`~sympy_extras.solvers.dsolve.dsolve`, the equations in the
constants by the native port of SymPy's ``solve``
(:func:`~sympy_extras.solvers.solvers.solve_equation`), the linear systems
of the polynomial ansatz by :func:`~sympy_extras.matrices.linalg.nullspace`
and the checks by the native ``simplify``.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations_with_replacement
from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Function, UndefinedFunction, count_ops, diff, expand
from sympy_extras.core.mul import mul
from sympy_extras.core.numbers import Integer, Rational
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.matrices.dense import ExprMatrix
from sympy_extras.matrices.linalg import nullspace
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import Poly, cancel
from sympy_extras.polys.rationaltools import together
from sympy_extras.settings import settings
from sympy_extras.simplify.radsimp import fraction
from sympy_extras.simplify.simplify import simplify

from ._names import is_constant_name, names_in
from .pde_common import (JetEquation, arbitrary_functions, as_zero, check_explicit, check_implicit, is_zero,
                         isolated_root, replaced)

__all__ = ['QuasilinearEquation', 'quasilinear_equation', 'first_integrals', 'some_first_integrals',
           'polynomial_first_integrals',
           'Characteristics', 'characteristics', 'pdsolve_first_order', 'cauchy_problem']


class QuasilinearEquation:
    """A first order quasilinear equation `\\sum a_i u_{x_i} = g`.

    Attributes
    ==========

    u : AppliedUndef
        The unknown.
    variables : tuple of Symbol
        The independent variables.
    U : Symbol
        The symbol standing for ``u`` in the coefficients.
    coefficients : tuple of Expr
        The `a_i`, in the variables and ``U``.
    rhs : Expr
        `g`, in the variables and ``U``.
    linear : bool
        Whether the `a_i` are free of ``U`` and `g` is linear in it (a
        linear equation).
    """

    def __init__(self, u: AppliedUndef, variables: tuple[Symbol, ...], U: Symbol, coefficients: tuple[Expr, ...],
                 rhs: Expr) -> None:
        self.u: Final[AppliedUndef] = u
        self.variables: Final[tuple[Symbol, ...]] = variables
        self.U: Final[Symbol] = U
        self.coefficients: Final[tuple[Expr, ...]] = coefficients
        self.rhs: Final[Expr] = rhs
        self.linear: Final[bool] = (not any(a.has(U) for a in coefficients)
                                    and diff(rhs, U, 2) == 0 and not diff(rhs, U).has(U))

    def field(self) -> list[Expr]:
        """The characteristic field `(a_1, \\ldots, a_n, g)` on the
        variables and ``U``."""
        return list(self.coefficients) + [self.rhs]

    def __repr__(self) -> str:
        return 'QuasilinearEquation(%s, %s)' % (list(self.coefficients), self.rhs)


def quasilinear_equation(equation: Basic, u: AppliedUndef) -> Optional[QuasilinearEquation]:
    """The coefficients of a first order equation linear in the first
    derivatives of ``u`` (``None`` for any other equation).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_first_order import quasilinear_equation
    >>> x, y = symbols('x y')
    >>> u = Function('u')(x, y)
    >>> q = quasilinear_equation(u*u.diff(x) + u.diff(y) - x, u)
    >>> q.coefficients, q.rhs, q.linear
    ((_U, 1), x, False)
    >>> quasilinear_equation(u.diff(x)**2 + u.diff(y), u) is None
    True
    """
    jet = JetEquation(equation, u)
    if jet.order != 1:
        return None
    n = len(jet.variables)
    E = jet.expression
    derivatives: list[Symbol] = []
    for i in range(n):
        found = jet.jet(tuple(1 if j == i else 0 for j in range(n)))
        derivatives.append(found if found is not None else Dummy('unused'))
    coefficients: list[Expr] = []
    for d in derivatives:
        a = diff(E, d)
        if any(a.has(t) for t in derivatives):
            return None
        coefficients.append(a)
    rest = replaced(E, {s: Integer(0) for s in derivatives})
    if all(a == 0 for a in coefficients):
        return None
    return QuasilinearEquation(u, jet.variables, jet.U, tuple(coefficients), -rest)


# ---------------------------------------------------------------------------
# first integrals

def _limit(timeout: Optional[float]) -> Optional[float]:
    return settings.timeout if timeout is None else timeout


def _normal(e: Expr) -> Expr:
    """A rational function in lowest terms, ``e`` itself otherwise."""
    result = attempt(lambda: cancel(e), settings.timeout, native=True)
    return result if result is not None else e


def _dsolve(equation: Basic, f: AppliedUndef, timeout: Optional[float]) -> Optional[list[Eq]]:
    from .dsolve import dsolve
    return attempt(lambda: dsolve(equation, f), timeout, native=True)


def _solve_for(e: Expr, v: Symbol, timeout: Optional[float], one: bool = False) -> list[Expr]:
    """The solutions of ``e = 0`` for ``v`` (linear ones natively; the
    others by the native ``solve``, every branch, as candidates; with
    ``one``, the principal branch of an isolated occurrence of ``v`` is
    enough: the caller verifies it and needs no other)."""
    a = diff(e, v)
    if a != 0 and not a.has(v):
        b = replaced(e, {v: Integer(0)})
        if not b.has(v):
            return [_normal(-b/a)]
    simple = isolated_root(e, v) if one else None
    if simple is not None and not simple.has(v):
        return [simple]
    from .solvers import solve_equation
    found = attempt(lambda: solve_equation(e, v, cases=False), timeout, native=True)
    return found if found is not None else []


def _ode_constants(e: Basic) -> list[Symbol]:
    return sorted((c for c in e.free_symbols if is_constant_name(c.name)), key=lambda c: c.name)


def _is_first_integral(phi: Expr, field: Sequence[Expr], variables: Sequence[Symbol],
                       timeout: Optional[float]) -> bool:
    """Whether ``phi`` is proved constant along the field."""
    if not phi.free_symbols & set(variables):
        return False
    derivative = add(*[a*diff(phi, v) for a, v in zip(field, variables)])
    return is_zero(_normal(derivative), timeout)


def _rank_at(functions: Sequence[Expr], variables: Sequence[Symbol]) -> int:
    """The rank of the Jacobian of ``functions`` at rational points (the
    largest found at a few points; a lower bound of the generic rank)."""
    best = 0
    points = [[Rational(3 + 2*k + 5*i, 7 + 3*i + k) for i in range(len(variables))] for k in range(3)]
    for point in points:
        rule: dict[Basic, Basic] = dict(zip(variables, point))
        rows: list[list[Fraction]] = []
        ok = True
        for f in functions:
            row: list[Fraction] = []
            for v in variables:
                value = simplify(replaced(diff(f, v), rule))
                if not isinstance(value, Rational):
                    ok = False
                    break
                row.append(Fraction(value.p, value.q))
            if not ok:
                break
            rows.append(row)
        if ok:
            best = max(best, _fraction_rank(rows))
    return best


def _fraction_rank(rows: list[list[Fraction]]) -> int:
    """The rank of a matrix of fractions by Gaussian elimination."""
    m = [list(r) for r in rows]
    rank = 0
    columns = len(m[0]) if m else 0
    for c in range(columns):
        pivot = next((i for i in range(rank, len(m)) if m[i][c] != 0), None)
        if pivot is None:
            continue
        m[rank], m[pivot] = m[pivot], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][c] != 0:
                factor = m[i][c]/m[rank][c]
                m[i] = [a - factor*b for a, b in zip(m[i], m[rank])]
        rank += 1
    return rank


def _independent(found: list[Expr], candidate: Expr, variables: Sequence[Symbol]) -> bool:
    """Whether ``candidate`` is certified independent of ``found``."""
    return _rank_at(found + [candidate], variables) == len(found) + 1


def polynomial_first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], degree: int = 2,
                               timeout: Optional[float] = None) -> list[Expr]:
    """A basis of the polynomial first integrals of degree at most
    ``degree`` (without constant term) of a field of rational functions
    with rational coefficients, by undetermined coefficients.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.pde_first_order import polynomial_first_integrals
    >>> x, y, u = symbols('x y u')
    >>> polynomial_first_integrals([y - u, u - x, x - y], [x, y, u])
    [u + x + y, u*x + u*y + x*y, u**2 + x**2 + y**2]
    """
    numerators: list[Expr] = []
    denominators: list[Expr] = []
    for a in field:
        p, q = fraction(together(a))
        numerators.append(p)
        denominators.append(q)
    scaled: list[Expr] = []
    for i, p in enumerate(numerators):
        others = mul(*[q for j, q in enumerate(denominators) if j != i])
        scaled.append(expand(p*others))
    # (the field scaled by the common denominator has the same first integrals)
    monomials: list[Expr] = []
    for d in range(1, degree + 1):
        for combination in combinations_with_replacement(variables, d):
            monomials.append(mul(*combination))
    unknowns = [Dummy('c%d' % i) for i in range(len(monomials))]
    ansatz = add(*[c*m for c, m in zip(unknowns, monomials)])
    condition = expand(add(*[a*diff(ansatz, v) for a, v in zip(scaled, variables)]))
    try:
        polynomial = Poly(condition, *variables)
    except BasePolynomialError:
        return []
    rows: list[list[Expr]] = []
    for coefficient in polynomial.coeffs():
        row: list[Expr] = []
        for c in unknowns:
            row.append(diff(coefficient, c))
        if any(r.has(*unknowns) for r in row):
            return []
        rows.append(row)
    if not rows:
        return []
    found = attempt(lambda: nullspace(ExprMatrix.from_rows(rows)), _limit(timeout), native=True)
    if found is None:
        return []
    result: list[Expr] = []
    for vector in found:
        integral = expand(add(*[e*m for e, m in zip(vector.entries, monomials)]))
        if integral != 0:
            result.append(integral)
    return result


class _Integrated:
    """A variable integrated along the characteristics: its first
    integral in the parameter, the variable and the constants of the
    earlier ones, and its value in the parameter and the constants when
    the solution is explicit."""

    def __init__(self, constant: Dummy, integral: Expr, value: Optional[Expr]) -> None:
        self.constant: Final[Dummy] = constant
        self.integral: Final[Expr] = integral
        self.value: Final[Optional[Expr]] = value


def _integrate_variable(ratio: Expr, t: Symbol, v: Symbol, K: Dummy, timeout: Optional[float]
                        ) -> Optional[tuple[Expr, Optional[Expr]]]:
    """A first integral of `dv/dt = ratio(t, v, constants)`: the constant
    of the general solution solved for, and the explicit solution with
    that constant written as ``K`` (when there is one)."""
    if not ratio.has(v):
        # a quadrature: v - integral of the ratio
        from sympy_extras.integrals.indefinite import closed_antiderivative
        primitive = ratio*t if not ratio.has(t) else \
            attempt(lambda: closed_antiderivative(ratio, t), timeout, native=True)
        if primitive is not None:
            return v - primitive, primitive + K
    X = Function('X_')(t)
    solutions = _dsolve(Eq(diff(X, t), replaced(ratio, {v: X})), X, timeout)
    if not solutions:
        return None
    for s in solutions:
        constants = _ode_constants(s)
        if len(constants) != 1:
            continue
        C = constants[0]
        difference = replaced(s.lhs - s.rhs, {X: v})
        if difference.has(X):
            continue
        for value in _solve_for(difference, C, timeout, one=True):
            if value.has(C) or not value.has(v):
                continue
            explicit: Optional[Expr] = None
            if s.lhs == X and not s.rhs.has(X):
                explicit = replaced(s.rhs, {C: K})
            return value, explicit
    return None


class Characteristics:
    """First integrals of a characteristic field.

    Attributes
    ==========

    variables : tuple of Symbol
        The coordinates of the field.
    integrals : list of Expr
        Functionally independent first integrals, in the coordinates.
    parameter : Symbol or None
        The variable along which the characteristics were integrated.
    explicit : dict
        For each variable integrated explicitly, its value along the
        characteristic in the parameter and the integrals (as the
        placeholders of :attr:`constants`).
    constants : dict
        The placeholder of each integral (a ``Dummy``) to the integral.
    """

    def __init__(self, variables: tuple[Symbol, ...], integrals: list[Expr], parameter: Optional[Symbol],
                 explicit: dict[Symbol, Expr], constants: dict[Dummy, Expr]) -> None:
        self.variables: Final[tuple[Symbol, ...]] = variables
        self.integrals: Final[list[Expr]] = integrals
        self.parameter: Final[Optional[Symbol]] = parameter
        self.explicit: Final[dict[Symbol, Expr]] = explicit
        self.constants: Final[dict[Dummy, Expr]] = constants


def _time_order(field: Sequence[Expr], variables: Sequence[Symbol]) -> list[int]:
    """The indices of the variables which may parametrize the
    characteristics, the most convenient first: a nonzero constant
    coefficient, then one depending on its own variable only."""
    candidates = [i for i, a in enumerate(field) if a != 0]

    def key(i: int) -> tuple[int, int, str]:
        a = field[i]
        rank = 0 if a.is_number else (1 if a.free_symbols <= {variables[i]} else 2)
        ops = count_ops(a)
        return (rank, ops.p if isinstance(ops, Integer) else 0, str(variables[i]))
    return sorted(candidates, key=key)


def characteristics(field: Sequence[Expr], variables: Sequence[Symbol], wanted: Optional[int] = None,
                    order: Optional[Sequence[Symbol]] = None, timeout: Optional[float] = None
                    ) -> Optional[Characteristics]:
    """``wanted`` (by default one less than the number of variables)
    functionally independent first integrals of the field, or ``None``.

    ``order`` lists the variables in the order in which they should be
    integrated (the unknown of a linear equation last, so that its
    solution is explicit in the others).
    """
    timeout = _limit(timeout)
    variables = tuple(variables)
    m = len(variables)
    count = m - 1 if wanted is None else wanted
    field = [_normal(a) for a in field]
    candidates = _time_order(field, variables)
    if order is not None and len(order) > 1:
        # (the last variable of the order, the unknown, parametrizes last)
        last = variables.index(order[-1])
        candidates = [k for k in candidates if k != last] + [k for k in candidates if k == last]
    for k in candidates[:2]:
        found = _along(field, variables, k, count, order, timeout)
        if found is not None:
            return found
    integrals = _polynomial_basis(field, variables, count, [], timeout)
    if integrals is not None and len(integrals) >= count:
        return Characteristics(variables, integrals[:count], None, {}, {})
    return None


def _polynomial_basis(field: Sequence[Expr], variables: tuple[Symbol, ...], count: int, found: list[Expr],
                      timeout: Optional[float]) -> Optional[list[Expr]]:
    """``found`` completed by polynomial first integrals of degree at most
    three to ``count`` independent integrals, when the field has rational
    coefficients."""
    result = list(found)
    for degree in (1, 2, 3):
        if len(result) >= count:
            break
        for candidate in polynomial_first_integrals(field, variables, degree, timeout):
            if len(result) >= count:
                break
            if not _is_first_integral(candidate, field, variables, timeout):
                continue
            if _independent(result, candidate, variables):
                result.append(candidate)
    return result


def _along(field: Sequence[Expr], variables: tuple[Symbol, ...], k: int, count: int,
           order: Optional[Sequence[Symbol]], timeout: Optional[float], stop_after: int = 0
           ) -> Optional[Characteristics]:
    """The first integrals by integrating along the variable ``k`` (at
    most ``stop_after`` of them when it is positive)."""
    t = variables[k]
    ratios: dict[Symbol, Expr] = {}
    for j, v in enumerate(variables):
        if j != k:
            ratios[v] = _normal(field[j]/field[k])
    pending = [v for v in (order if order is not None else variables) if v != t and v in ratios]
    done: dict[Symbol, _Integrated] = {}
    progress = True
    while pending and progress and not (stop_after and len(done) >= stop_after):
        progress = False
        for v in list(pending):
            if stop_after and len(done) >= stop_after:
                break
            ratio = ratios[v]
            others = [w for w in ratio.free_symbols & set(variables) if w != t and w != v]
            if any(w not in done or done[w].value is None for w in others):
                continue
            rule: dict[Basic, Basic] = {}
            for w in others:
                value = done[w].value
                assert value is not None
                rule[w] = value
            K = Dummy('K_' + v.name)
            found = _integrate_variable(_normal(replaced(ratio, rule)), t, v, K, timeout)
            if found is None:
                continue
            integral, explicit = found
            done[v] = _Integrated(K, integral, explicit)
            pending.remove(v)
            progress = True
    # the integrals in the variables (the constants of the earlier ones
    # replaced by their integrals)
    constants: dict[Dummy, Expr] = {}
    integrals: list[Expr] = []
    names: dict[Basic, Basic] = {}
    for v in (order if order is not None else variables):
        if v not in done:
            continue
        item = done[v]
        integral = replaced(item.integral, names)
        integral = _tidy(integral)
        names[item.constant] = integral
        constants[item.constant] = integral
        if not _is_first_integral(integral, field, variables, timeout):
            # (not proved: left out; the later integrals are verified on
            # their own)
            continue
        integrals.append(integral)
    values: dict[Symbol, Expr] = {}
    for v, item in done.items():
        if item.value is not None:
            values[v] = item.value
    if len(integrals) < count:
        completed = _polynomial_basis(field, variables, count, integrals, timeout)
        if completed is None or len(completed) < count:
            return None
        return Characteristics(variables, completed[:count], t, values, constants)
    # (the integrals along a variable are independent: each one has a
    # variable which the earlier ones do not have)
    return Characteristics(variables, integrals if count == 0 else integrals[:count], t, values, constants)


def _tidy(e: Expr) -> Expr:
    """A simpler form of a first integral, when the native ``simplify``
    finds one within the time limit."""
    result = attempt(lambda: simplify(e), settings.timeout, native=True)
    return result if result is not None else e


def some_first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], timeout: Optional[float] = None,
                         stop_after: int = 0) -> list[Expr]:
    """The first integrals found by integrating along the two most
    convenient variables (as many as are found, maybe none; at most
    ``stop_after`` along each when it is positive), each verified.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.pde_first_order import some_first_integrals
    >>> x, y, z = symbols('x y z')
    >>> some_first_integrals([x, -y, 1], [x, y, z])
    [x*exp(-z), y*exp(z), x*y, z - log(x)]
    """
    timeout = _limit(timeout)
    variables = tuple(variables)
    field = [_normal(a) for a in field]
    found: list[Expr] = []
    for k in _time_order(field, variables)[:2]:
        result = _along(field, variables, k, 0, None, timeout, stop_after)
        if result is None:
            continue
        for phi in result.integrals:
            if phi not in found:
                found.append(phi)
    return found


def first_integrals(field: Sequence[Expr], variables: Sequence[Symbol], timeout: Optional[float] = None
                    ) -> Optional[list[Expr]]:
    """``n - 1`` functionally independent first integrals of the field
    `\\sum a_i \\partial_{x_i}` on ``n`` variables, or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import symbols
    >>> from sympy_extras.solvers.pde_first_order import first_integrals
    >>> x, y, z = symbols('x y z')
    >>> first_integrals([y, -x], [x, y])
    [x**2/2 + y**2/2]
    >>> first_integrals([x, y, z], [x, y, z])
    [y/x, z/x]
    """
    found = characteristics(field, variables, timeout=timeout)
    return found.integrals if found is not None else None


# ---------------------------------------------------------------------------
# general solutions

def _taken(equation: Basic, u: AppliedUndef) -> set[str]:
    return names_in([as_zero(equation), u])


def pdsolve_first_order(equation: Basic, u: AppliedUndef, timeout: Optional[float] = None) -> list[Eq]:
    """The general solution of a first order quasilinear equation by the
    method of characteristics, ``[]`` when the characteristic system is
    not integrated.

    The solution is ``Eq(u, ...)`` with an arbitrary function ``F`` of the
    first integrals which are free of ``u`` when they are `n - 1` and the
    last integral can be solved for ``u`` (an explicit solution), an
    implicit relation ``Eq(psi, F(phi_1, ...))`` (``u`` on both sides)
    otherwise. Every solution is verified by substitution.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde_first_order import pdsolve_first_order
    >>> x, y, z = symbols('x y z')
    >>> u = Function('u')(x, y)
    >>> pdsolve_first_order(u.diff(x) + u.diff(y) - x*y, u)
    [Eq(u(x, y), -x**3/6 + x**2*y/2 + F(-x + y))]
    >>> pdsolve_first_order(x*u.diff(x) + y*u.diff(y) - u**2, u)
    [Eq(u(x, y), 1/(-F(y/x) - log(x)))]
    >>> pdsolve_first_order(u*u.diff(x) + u.diff(y), u)
    [Eq(u(x, y), F(-x + y*u(x, y)))]
    >>> v = Function('v')(x, y, z)
    >>> pdsolve_first_order(v.diff(x) + v.diff(y) + v.diff(z), v)
    [Eq(v(x, y, z), F(-x + y, -x + z))]
    """
    timeout = _limit(timeout)
    q = quasilinear_equation(equation, u)
    if q is None:
        return []
    taken = _taken(equation, u)
    F = arbitrary_functions(taken, 1)[0]
    n = len(q.variables)
    order = list(q.variables) + [q.U]
    found = characteristics(q.field(), list(q.variables) + [q.U], wanted=n, order=order, timeout=timeout)
    if found is None:
        return []
    solutions: list[Eq] = []
    # the explicit route: the unknown integrated last, explicitly, along
    # integrals of the variables which are free of it
    explicit = _explicit_solution(q, found, F, timeout)
    if explicit is not None:
        solutions.append(explicit)
        return solutions
    relation = _implicit_solution(q, found, F, timeout)
    if relation is not None:
        solutions.append(relation)
    return solutions


def _explicit_solution(q: QuasilinearEquation, found: Characteristics, F: UndefinedFunction,
                       timeout: Optional[float]) -> Optional[Eq]:
    U = q.U
    value = found.explicit.get(U)
    if value is None or found.parameter is None:
        return None
    free = [phi for phi in found.integrals if not phi.has(U)]
    if len(free) != len(q.variables) - 1:
        return None
    # the placeholders: those of the free integrals become the integrals,
    # the one of U the arbitrary function of the free ones
    own: Optional[Dummy] = None
    rule: dict[Basic, Basic] = {}
    for K, phi in found.constants.items():
        if phi.has(U):
            own = K
        else:
            rule[K] = phi
    if own is None:
        return None
    applied = F(*free)
    rule[own] = applied
    solution = replaced(value, rule)
    if solution.has(U) or not solution.has(applied):
        return None
    solution = _tidy_solution(solution)
    if not check_explicit(Eq(add(*[a.subs(U, q.u)*diff(q.u, v) for a, v in zip(q.coefficients, q.variables)]),
                             q.rhs.subs(U, q.u)), q.u, solution, timeout):
        return None
    return Eq(q.u, solution)


def _tidy_solution(e: Expr) -> Expr:
    """The expanded solution when it has no more operations."""
    expanded = attempt(lambda: expand(e), settings.timeout, native=True)
    if expanded is None:
        return e
    before, after = count_ops(e), count_ops(expanded)
    if isinstance(before, Integer) and isinstance(after, Integer) and after.p <= before.p:
        return expanded
    return e


def _equation_of(q: QuasilinearEquation) -> Expr:
    return add(*[replaced(a, {q.U: q.u})*diff(q.u, v) for a, v in zip(q.coefficients, q.variables)]) \
        - replaced(q.rhs, {q.U: q.u})


def _implicit_solution(q: QuasilinearEquation, found: Characteristics, F: UndefinedFunction,
                       timeout: Optional[float]) -> Optional[Eq]:
    U = q.U
    with_u = [phi for phi in found.integrals if phi.has(U)]
    if not with_u:
        return None
    # the integral with the unknown of the fewest operations on the left
    def ops(e: Expr) -> int:
        c = count_ops(e)
        return c.p if isinstance(c, Integer) else 0
    lhs = min(with_u, key=ops)
    args = [phi for phi in found.integrals if phi is not lhs]
    equation = _equation_of(q)
    rhs = F(*args)
    # solved for U when the arguments are free of it and the root is unique
    if not any(a.has(U) for a in args):
        W = Dummy('W')
        roots = _solve_for(lhs - W, U, timeout)
        if len(roots) == 1 and not roots[0].has(U):
            value = replaced(roots[0], {W: rhs})
            if check_explicit(equation, q.u, value, timeout):
                return Eq(q.u, value)
    if lhs == U and args:
        relation = replaced(U - rhs, {U: q.u})
        if check_implicit(equation, q.u, relation, timeout):
            return Eq(q.u, replaced(rhs, {U: q.u}))
    relation = replaced(lhs - rhs, {U: q.u})
    if check_implicit(equation, q.u, relation, timeout):
        return Eq(replaced(lhs, {U: q.u}), replaced(rhs, {U: q.u}))
    return None


# ---------------------------------------------------------------------------
# Cauchy problems

def _curve_parameters(key: AppliedUndef, equation: Expr, u: AppliedUndef) -> list[Symbol]:
    """The parameters of the data manifold: the symbols of the arguments
    of ``key`` which are no parameters of the equation."""
    params_of_equation = equation.free_symbols - set(u.args)
    return sorted((s for s in key.free_symbols if s not in params_of_equation), key=lambda s: s.name)


def cauchy_problem(equation: Basic, u: AppliedUndef, ics: dict[Expr, Expr],
                   timeout: Optional[float] = None) -> list[Eq]:
    """The solution of a first order quasilinear equation with data on a
    manifold of dimension `n - 1`, ``[]`` when it is not found.

    ``ics`` has one item ``{u(g_1, ..., g_n): h}``: the arguments are a
    parametrization of the manifold by the symbols they contain which are
    no parameters of the equation (``u(x, 0)``: the line `y = 0`
    parametrized by `x`; ``u(s, s**2)``: a parabola), ``h`` the value of
    ``u`` there. The solution is returned when it is verified by
    substitution in the equation and in the data; it is then the solution
    near the manifold wherever the data are not characteristic.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.solvers.pde_first_order import cauchy_problem
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> cauchy_problem(u.diff(t) + 2*u.diff(x), u, {u.subs(t, 0): sin(x)})
    [Eq(u(x, t), -sin(2*t - x))]
    >>> cauchy_problem(u.diff(t) + u*u.diff(x), u, {u.subs(t, 0): x})
    [Eq(u(x, t), x/(t + 1))]
    """
    timeout = _limit(timeout)
    if len(ics) != 1:
        raise ValueError("one condition is expected, on a manifold of dimension n - 1")
    key, data = next(iter(ics.items()))
    if not isinstance(key, AppliedUndef) or key.function != u.function or len(key.args) != len(u.args):
        raise ValueError("the condition must be on %s at other arguments, got %s" % (u.func, key))
    q = quasilinear_equation(equation, u)
    if q is None:
        return []
    n = len(q.variables)
    eq0 = as_zero(equation)
    parameters = _curve_parameters(key, eq0, u)
    if len(parameters) != n - 1:
        raise ValueError("the data manifold %s must have %d parameters" % (key, n - 1))
    # (the parameters renamed: u(x, 0) uses the variable x as a parameter)
    s = [Dummy('s%d' % i) for i in range(n - 1)]
    rename: dict[Basic, Basic] = dict(zip(parameters, s))
    curve: list[Expr] = []
    for a in key.args:
        assert isinstance(a, Expr)
        curve.append(replaced(a, rename))
    h = replaced(data, rename)
    general = pdsolve_first_order(equation, u, timeout)
    results: list[Eq] = []
    for solution in general:
        relation = _relation(solution, u, q.U)
        if relation is None:
            continue
        lhs, _, args = relation
        on_data: dict[Basic, Basic] = dict(zip(q.variables, curve))
        on_data[q.U] = h
        w = [replaced(a, on_data) for a in args]
        psi = replaced(lhs, on_data)
        W = [Dummy('w%d' % i) for i in range(n - 1)]
        for inverse in _inverses(w, s, W, timeout):
            value = _normal(replaced(psi, inverse))
            if value.has(*s):
                continue
            # F(W) = value: the relation lhs = F(args) with that F, solved for U
            for result in _explicit_candidates(lhs, replaced(value, dict(zip(W, args))), q, timeout):
                if any(r.rhs == result for r in results):
                    continue
                if not check_explicit(_equation_of(q), q.u, result, timeout):
                    continue
                if not is_zero(replaced(result, dict(zip(q.variables, curve))) - h, timeout):
                    continue
                results.append(Eq(q.u, _tidy(result)))
    return results


def _relation(solution: Eq, u: AppliedUndef, U: Symbol) -> Optional[tuple[Expr, UndefinedFunction, list[Expr]]]:
    """The general solution as ``psi(x, U) = F(args)``: the left side, the
    arbitrary function and its arguments (``U`` for ``u``)."""
    lhs = replaced(solution.lhs, {u: U})
    rhs = replaced(solution.rhs, {u: U})
    functions = [f for f in (lhs.atoms(AppliedUndef) | rhs.atoms(AppliedUndef))
                 if isinstance(f, AppliedUndef) and f.function != u.function]
    if len(functions) != 1:
        return None
    f = functions[0]
    assert isinstance(f, AppliedUndef)
    args = [a for a in f.args if isinstance(a, Expr)]
    if lhs.has(f):
        return None
    if rhs == f:
        return lhs, f.function, args
    # an explicit solution U = phi(x, F(args)): solved for F
    W = Dummy('W')
    roots = _solve_for(replaced(rhs, {f: W}) - lhs, W, settings.timeout)
    if len(roots) != 1:
        return None
    return roots[0], f.function, args


def _inverses(w: list[Expr], s: list[Dummy], W: list[Dummy], timeout: Optional[float]) -> list[dict[Basic, Basic]]:
    """The solutions of ``w_i(s) = W_i`` for ``s`` (equation by equation)."""
    results: list[dict[Basic, Basic]] = [{}]
    for i in range(len(s)):
        extended: list[dict[Basic, Basic]] = []
        for partial in results:
            target: Symbol = s[i]
            equation_ = replaced(w[i], partial) - W[i]
            if not equation_.has(target):
                # another parameter may occur: take the first one there is
                others = [p for p in s if equation_.has(p) and p not in partial]
                if not others:
                    continue
                target = others[0]
            for root in _solve_for(_numerator(equation_), target, timeout):
                if root.has(*[p for p in s]):
                    continue
                rule: dict[Basic, Basic] = {}
                for k, v in partial.items():
                    assert isinstance(v, Expr)
                    rule[k] = replaced(v, {target: root})
                rule[target] = root
                extended.append(rule)
        results = extended
    return [r for r in results if len(r) == len(s)]


def _numerator(e: Expr) -> Expr:
    p, _ = fraction(together(e))
    return p


def _explicit_candidates(lhs: Expr, rhs: Expr, q: QuasilinearEquation, timeout: Optional[float]) -> list[Expr]:
    """The values of ``U`` with ``lhs = rhs``."""
    found = _solve_for(_numerator(_normal(lhs - rhs)), q.U, timeout)
    return [r for r in found if not r.has(q.U)]
