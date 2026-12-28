"""Ordinary differential equations solved through their point symmetries.

SymPy's :func:`sympy.dsolve` has a ``lie_group`` hint for first order
equations with heuristics for the infinitesimals. Here the symmetries of an
equation of any order are computed from the determining equations with a
polynomial ansatz (:mod:`sympy_extras.solvers.lie`), and a symmetry is used
in the classical way: in canonical coordinates `(r, s)` in which the
symmetry is the translation `\\partial_s`, the equation does not contain
`s`, so an equation of order `n` becomes one of order `n - 1` for
`v = ds/dr` (a quadrature when `n = 1`), which is handed to SymPy's
``dsolve``.

The module works on the objects of the core and imports no SymPy: the
symmetries, the jets, the cancellations and the simplifications are the
native ones, the first order equations go to the native
:func:`~sympy_extras.solvers.first_order.dsolve_first_order`, and a
solution is checked by :func:`check_ode_solution`, a port of SymPy's
``checkodesol`` (``sympy.solvers.ode.subscheck``) on the core.
:mod:`sympy_extras.solvers.ode_sympy` is its face on SymPy objects. The
reduced equations are solved by the native classical hints of
:func:`~sympy_extras.solvers.dsolve.dsolve`, the canonical coordinates
and the implicit solutions by the native port of SymPy's ``solve``
(:func:`~sympy_extras.solvers.solvers.solve_equation`), and the
quadratures come from the native indefinite integration
(:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`).

The steps which may not terminate (integration, ``dsolve`` and ``solve``
of SymPy, the verification of the solutions) run under a time limit, see
:mod:`sympy_extras._timeout`.

References
==========

.. [Hydon] P. E. Hydon, Symmetry Methods for Differential Equations,
   Cambridge University Press 2000, chapters 2-4.
.. [Stephani] H. Stephani, Differential Equations: Their Solution Using
   Symmetries, Cambridge University Press 1989.

Examples
========

>>> import sympy_extras.interop  # SymPy's dsolve, solve and integrate (the *_of_core functions)
>>> from sympy_extras.core import Function, symbols
>>> from sympy_extras.solvers.ode import dsolve_lie
>>> x = symbols('x')
>>> y = Function('y')(x)
>>> dsolve_lie(y.diff(x, 2) - y.diff(x)**2/y, y)
[Eq(y(x), exp(C1*x + C2))]
"""
# ---------------------------------------------------------------------
# PORTED FROM SYMPY: sympy/solvers/ode/subscheck.py (SymPy 1.14)
# Copyright (c) 2006-2023 SymPy Development Team. BSD 3-clause license,
# see sympy_extras/LICENSE-SymPy.
# Changes: checkodesol for one equation and one solution on the typed core
# (check_ode_solution, True, False or None: False only for a residual
# shown nonzero numerically, issue #25), sub_func_doit, strict typing.
# ---------------------------------------------------------------------
from __future__ import annotations

import random
from typing import Callable, Final, Optional, Sequence, TypeVar, Union

from sympy_extras._numeric import reliable_complex
from sympy_extras._special_values import Point, condition_point
from sympy_extras._timeout import attempt
from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Application, AppliedUndef, Derivative, Function, Subs, count_ops, diff, expand
from sympy_extras.core.logic import And, BooleanFalse, BooleanTrue, Or, not_, true
from sympy_extras.core.numbers import Integer, Rational, nan, zoo
from sympy_extras.core.order import Order
from sympy_extras.core.relational import Eq, Ne
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise_fold
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.settings import configure, settings
from sympy_extras.simplify.simplify import besselsimp, posify, simplify
from sympy_extras.simplify.trigsimp import trigsimp

from ._names import Aside, free_name, is_constant_name, names_in
from ._special_values import ode_order, proved_identically_zero, solution_cases
from .lie import Equation, JetSpace, Symmetry, symmetries, _as_zero, _leading_derivatives, _linear_leading, _replaced, \
    _solve_for
from .linear_ode import has_integral
from .undefinedpartials import UndefinedPartials
from .ivp import ConditionsLike

__all__ = ['ode_symmetries', 'canonical_coordinates', 'reduce_order', 'dsolve_lie', 'solve_ode',
           'check_ode_solution', 'ReducedODE', 'at_other_arguments']

#: the default ``timeout`` argument: the value of
#: :data:`sympy_extras.settings.settings.timeout` at call time
DEFAULT_TIMEOUT = -1.0

T = TypeVar('T')

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)
#: the seconds of the quick proof that a residual is zero, before simplify
_QUICK_PROOF_SECONDS = 1.0
#: the failures of a numerical check of a residual
_CHECK_FAILURES = _FAILURES + (ArithmeticError, RecursionError)


def _limit(timeout: Optional[float]) -> Optional[float]:
    """The time limit to use: the global setting for the default marker."""
    return settings.timeout if timeout == DEFAULT_TIMEOUT else timeout


def _expr(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("expected an expression, got %s" % (e,))
    return e


def _normal(e: Expr) -> Expr:
    """``e`` in lowest terms (``e`` itself when the native ``cancel``
    cannot take its coefficients)."""
    try:
        return cancel(e)
    except _FAILURES:
        return e


# ---------------------------------------------------------------------------
# the steps which stay on SymPy

def _with_limit(f: Callable[[], T], timeout: Optional[float]) -> Optional[T]:
    """``f()`` (a step on SymPy whose own limit is the one of the
    settings) within ``timeout`` seconds: the settings carry the limit
    for the duration of the step."""
    if timeout is None:
        with configure(no_timeout=True):
            return attempt(f, None, native=True)
    with configure(timeout=timeout):
        return attempt(f, timeout, native=True)


def _dsolve(equation: Basic, f: AppliedUndef, timeout: Optional[float]) -> Optional[list[Eq]]:
    """The solutions ``Eq`` of an ODE by the native classical methods
    (:func:`~sympy_extras.solvers.dsolve.dsolve`) within the time limit
    (``None`` when it gives up)."""
    from .dsolve import dsolve
    return attempt(lambda: dsolve(equation, f), timeout, native=True)


def _solve(e: Expr, v: Symbol, timeout: Optional[float]) -> list[Expr]:
    """The solutions of ``e = 0`` for ``v`` by the native port of SymPy's
    ``solve`` within the time limit (none when it gives up)."""
    from .solvers import solve_equation
    # (candidates, without the conditions on the constants and the variable under which an explicit
    # solution is the given branch of the implicit one: every branch solves the equation)
    return attempt(lambda: solve_equation(e, v, cases=False), timeout, native=True) or []


def _integral(e: Expr, v: Symbol, timeout: Optional[float]) -> Optional[Expr]:
    """An antiderivative by SymPy's ``integrate`` within the time limit,
    ``None`` when it gives up or leaves an ``Integral``."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    found = _with_limit(lambda: closed_antiderivative(e, v, cases=True), timeout)
    return found


def _quadrature(e: Expr, v: Symbol, timeout: Optional[float]) -> Expr:
    """An antiderivative as :func:`_integral`, and the unevaluated
    ``Integral`` (SymPy's, wrapped) when there is none."""
    found = _integral(e, v, timeout)
    if found is not None:
        return found
    from sympy_extras.integrals.integral import Integral
    return Integral(e, v)


# ---------------------------------------------------------------------------
# the symmetries and the canonical coordinates

def _natural_basis(eq: Expr, x: Symbol, ysym: Symbol) -> list[Expr]:
    """Functions appearing in the equation, candidates for the ansatz of
    the infinitesimals."""
    found: list[Expr] = []
    for f in sorted(eq.atoms(Application), key=str):
        if isinstance(f, AppliedUndef) or not isinstance(f, Expr) or not (f.free_symbols & {x, ysym}):
            continue
        if f not in found:
            found.append(f)
    return found[:4]


def _simplicity(sym: Symmetry) -> tuple[int, str]:
    ops = count_ops(list(sym.xi) + list(sym.eta))
    if not isinstance(ops, Integer):
        raise TypeError("expected an integer, got %s" % (ops,))
    return (ops.p, str(sym))


def ode_symmetries(ode: Equation, y: AppliedUndef, degree: int = 2,
                   basis: Sequence[Expr] = ()) -> list[Symmetry]:
    """The point symmetries of an ordinary differential equation with
    polynomial infinitesimals of total degree at most ``degree`` (times
    the functions of ``basis``), see
    :func:`sympy_extras.solvers.lie.symmetries`; sorted by the number of
    operations.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.ode import ode_symmetries
    >>> x = symbols('x')
    >>> y = Function('y')(x)
    >>> for X in ode_symmetries(y.diff(x, 2) + 2*y.diff(x)/x + y**5, y):
    ...     print(X.generator())
    x*d/dx - y/2*d/dy
    """
    found = symmetries(ode, y, degree=degree, basis=basis, superposition=True)
    return sorted(found, key=_simplicity)


def _constants(taken: set[Symbol], n: int) -> list[Symbol]:
    result: list[Symbol] = []
    k = 1
    while len(result) < n:
        c = Symbol('C%d' % k)
        if c not in taken:
            result.append(c)
        k += 1
    return result


def _first_integral(ode_rhs: Expr, Y: AppliedUndef, x: Symbol, ysym: Symbol,
                    timeout: Optional[float]) -> Optional[Expr]:
    """An invariant `r(x, y)` of `dy/dx = f(x, y)`: the constant of the
    general solution solved for."""
    sol = _dsolve(Eq(diff(Y, x), ode_rhs), Y, timeout)
    if sol is None:
        return None
    for candidate in sol:
        constants = [c for c in candidate.free_symbols if is_constant_name(c.name)]
        if len(constants) != 1:
            continue
        values = _solve(_expr(candidate.lhs) - _expr(candidate.rhs), constants[0], timeout)
        if values:
            return simplify(values[0].subs(Y, ysym))
    return None


def canonical_coordinates(symmetry: Symmetry, timeout: Optional[float] = DEFAULT_TIMEOUT
                          ) -> Optional[tuple[Expr, Expr]]:
    """Canonical coordinates `(r, s)` of a symmetry of an ordinary
    differential equation: `X r = 0` and `X s = 1`, so that `X` is
    `\\partial_s`. Expressions in the symbols of the independent and
    dependent variables, or ``None`` when they cannot be found (within
    ``timeout`` seconds per step).

    Examples
    ========

    >>> import sympy_extras.interop  # SymPy's routes of indefinite, if reached
    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.ode import canonical_coordinates, ode_symmetries
    >>> x = symbols('x')
    >>> y = Function('y')(x)
    >>> [X] = ode_symmetries(y.diff(x, 2) + 2*y.diff(x)/x + y**5, y)
    >>> canonical_coordinates(X)
    (sqrt(x)*y, log(x))
    """
    limit = _limit(timeout)
    jets = symmetry.jets
    if jets.p != 1 or jets.q != 1:
        raise ValueError("an ordinary differential equation with one unknown is expected")
    x, ysym = jets.x[0], jets.u[0]
    xi, eta = symmetry.xi[0], symmetry.eta[0]
    if xi == 0 and eta == 0:
        return None
    r: Optional[Expr]
    if xi == 0:
        r = x
        s = _integral(1/eta, ysym, limit)
    elif eta == 0:
        r = ysym
        s = _integral(1/xi, x, limit)
    else:
        Y = Function(free_name('Y', names_in([xi, eta])))(x)
        r = _first_integral(_expr((eta/xi).subs(ysym, Y)), Y, x, ysym, limit)
        if r is None:
            return None
        s = _transversal(r, xi, eta, x, ysym, limit)
    if r is None or s is None or has_integral(s):
        return None
    R, S = r, s
    check = attempt(lambda: (simplify(xi*diff(R, x) + eta*diff(R, ysym)),
                             simplify(xi*diff(S, x) + eta*diff(S, ysym) - 1)), limit, native=True)
    if check is None or check[0] != 0 or check[1] != 0:
        return None
    return r, s


def _transversal(r: Expr, xi: Expr, eta: Expr, x: Symbol, ysym: Symbol,
                 timeout: Optional[float]) -> Optional[Expr]:
    """`s` with `X s = 1`: the integral of `dx/\\xi` along `r` constant
    (or of `dy/\\eta`)."""
    rsym = Dummy('r')
    for solved, other, coefficient in ((ysym, x, xi), (x, ysym, eta)):
        for value in _solve(r - rsym, solved, timeout):
            integrand = _normal(_expr((1/coefficient).subs(solved, value)))
            s = _integral(integrand, other, timeout)
            if s is not None:
                return s.subs(rsym, r)
    return None


# ---------------------------------------------------------------------------
# the reduction of the order

class ReducedODE:
    """The reduction of an ordinary differential equation of order `n`
    by a symmetry.

    Attributes
    ==========

    r, s : Expr
        The canonical coordinates, expressions in the independent and
        dependent variables.
    variable : Symbol
        The symbol standing for ``r``.
    v : applied undefined function
        The unknown ``v(r) = ds/dr`` of the reduced equation.
    ode : Expr
        The reduced equation of order `n - 1` for ``v`` (for `n = 1` the
        expression ``v - G(r)``), equal to zero.
    """

    def __init__(self, r: Expr, s: Expr, variable: Symbol, v: AppliedUndef, ode: Expr) -> None:
        self.r: Final[Expr] = r
        self.s: Final[Expr] = s
        self.variable: Final[Symbol] = variable
        self.v: Final[AppliedUndef] = v
        self.ode: Final[Expr] = ode

    def __repr__(self) -> str:
        return "ReducedODE(r=%s, s=%s, ode=%s)" % (self.r, self.s, self.ode)


def _free_of(expr: Expr, symbols_: set[Symbol], timeout: Optional[float]) -> Optional[Expr]:
    """``expr`` simplified, if it does not depend on ``symbols_``."""
    e = _normal(expr)
    if e.free_symbols & symbols_:
        simplified = attempt(lambda: simplify(e), timeout, native=True)
        if simplified is None:
            return None
        e = simplified
    if e.free_symbols & symbols_:
        return None
    return e


def reduce_order(ode: Equation, y: AppliedUndef, symmetry: Symmetry,
                 timeout: Optional[float] = DEFAULT_TIMEOUT) -> Optional[ReducedODE]:
    """Reduce the order of an ordinary differential equation with a point
    symmetry, through its canonical coordinates.

    Examples
    ========

    >>> import sympy_extras.interop  # SymPy's integrate (the *_of_core functions)
    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.ode import reduce_order
    >>> from sympy_extras.solvers.lie import JetSpace, Symmetry
    >>> x = symbols('x')
    >>> y = Function('y')(x)
    >>> eq = y.diff(x, 2) - y.diff(x)**2/y
    >>> jets = JetSpace([y])
    >>> reduce_order(eq, y, Symmetry(jets, [0], [x*jets.u[0]]))
    ReducedODE(r=x, s=log(y)/x, ode=Derivative(v(r), r) + 2*v(r)/r)
    """
    limit = _limit(timeout)
    jets = JetSpace([y])
    x, ysym = jets.x[0], jets.u[0]
    eq = jets.to_jet(_as_zero(ode))
    n = jets.order(eq)
    if n == 0:
        return None
    coordinates = canonical_coordinates(symmetry, limit)
    if coordinates is None:
        return None
    r, s = coordinates
    leading = _leading_derivatives(jets, [eq], branch=True)
    y_n = jets.jet(0, (n,))
    if y_n not in leading:
        return None
    omega = leading[y_n]
    # derivatives of s with respect to r along solutions
    D_r = jets.total_derivative(r, 0)
    if D_r == 0:
        return None
    s_k: list[Expr] = [s]
    for _ in range(n):
        s_k.append(_normal(jets.total_derivative(s_k[-1], 0)/D_r))
    # (names which the equation does not use: y' = r*y + x with a
    # parameter r mixed it with the canonical coordinate)
    taken = names_in([_as_zero(ode), y, r, s])
    rsym = Symbol(free_name('r', taken))
    v_k = [Dummy('v_%d' % k) for k in range(n)]  # v_k stands for s^{(k+1)}
    # express y (or x), y_1, ..., y_{n-1} through r, v_1, ..., v_{n-1}
    substitutions: dict[Basic, Basic] = {}
    eliminated: Optional[Symbol] = None
    for candidate in (ysym, x):
        values = _solve(r - rsym, candidate, limit)
        if values:
            substitutions[candidate] = values[0]
            eliminated = candidate
            break
    if eliminated is None:
        return None
    remaining = {x, ysym} - {eliminated}
    for k in range(1, n):
        y_k = jets.jet(0, (k,))
        equation = _replaced(s_k[k], substitutions) - v_k[k - 1]
        solved = _solve(equation, y_k, limit)
        if not solved:
            return None
        substitutions[y_k] = solved[0]
    top = _replaced(s_k[n], {y_n: omega})
    for _ in range(n):
        new = _replaced(top, substitutions)
        if new == top:
            break
        top = new
    G = _free_of(top, remaining, limit)
    if G is None:
        return None
    v = Function(free_name('v', taken))(rsym)
    reduced: Expr
    if n == 1:
        reduced = v - G
    else:
        for k in range(n - 1, 0, -1):
            G = G.subs(v_k[k - 1], Derivative(v, (rsym, k - 1)) if k > 1 else v)
        reduced = Derivative(v, (rsym, n - 1)) - G
    return ReducedODE(r, s, rsym, v, reduced)


# ---------------------------------------------------------------------------
# the check of a solution

# PORTED FROM SYMPY: sympy/solvers/ode/subscheck.py:sub_func_doit
def _sub_func_doit(eq: Expr, func: Expr, new: Expr) -> Expr:
    """``eq`` with ``func`` replaced by ``new`` and its derivatives by the
    derivatives of ``new``; the function at other arguments, ``f(1)``, by
    ``new`` there (sympy/sympy#32046 DD4: ``C1*sin(x) + C2*cos(x) + f(1)``
    was found to solve ``f'' + f = f(1)``, ``f(1)`` left as a coefficient)."""
    values: dict[Basic, Basic] = {func: new}
    if isinstance(func, AppliedUndef):
        for node in eq.atoms(AppliedUndef):
            if isinstance(node, AppliedUndef) and node.func == func.func and node != func \
                    and len(node.args) == len(func.args):
                values[node] = new._xreplace_evaluated(dict(zip(func.args, node.args)))
    reps: dict[Basic, Basic] = dict(values)
    for d in eq.atoms(Derivative):
        if not isinstance(d, Derivative):
            continue
        if d.expr == func:
            reps[d] = diff(new, *d.variable_count)
        else:
            reps[d] = _replaced(d, values).doit()
    return _replaced(eq, reps)


def _solved_for(e: Expr, target: Expr, timeout: Optional[float]) -> Optional[list[Expr]]:
    """The solutions of ``e = 0`` for ``target`` (a function or a
    derivative, replaced by a dummy) by the native port of SymPy's
    ``solve`` within the time limit, ``None`` when it gives up."""
    from .solvers import solve_equation
    d = Dummy('f')
    # (candidates, as above)
    found = attempt(lambda: solve_equation(_replaced(e, {target: d}), d, cases=False), timeout, native=True)
    return None if found is None else [value.subs(d, target) for value in found]


def _linear_solution(e: Expr, target: Expr) -> Optional[list[Expr]]:
    """The solution of ``e = 0`` for ``target`` when ``e`` is linear in it
    (the derivative of a relation is linear in ``y'``), ``None``
    otherwise."""
    d = Dummy('f')
    linear = _replaced(e, {target: d})
    a = diff(linear, d)
    if a == 0 or a.has(d):
        return None
    b = linear.subs(d, _ZERO)
    return [_normal(-b/a)]


# PORTED FROM SYMPY: sympy/solvers/ode/subscheck.py:checkodesol
def check_ode_solution(ode: Equation, solution: Basic, f: AppliedUndef,
                       timeout: Optional[float] = DEFAULT_TIMEOUT, solve_for_func: bool = True) -> Optional[bool]:
    """Whether ``solution`` (``Eq(f, rhs)``, an implicit relation ``Eq(F(x,
    f), G(x, f))`` or the right-hand side alone) solves the ordinary
    differential equation, as SymPy's ``checkodesol`` proves it.

    An implicit relation ``F = G`` is differentiated: ``f'`` is solved
    from ``d(F - G)/dx = 0`` (it is linear there), the higher derivatives
    are its derivatives, and they are substituted into the equation,
    which checks every branch of the relation at once. The residual is
    evaluated first at a few points of the relation (a constant of the
    relation, or another symbol in which it is linear, taken from the
    relation at positive rational values of the others): a reliable
    nonzero value there shows the relation wrong. Otherwise it is
    simplified, and reduced modulo the relation (a constant replaced by
    its value from the relation) when it vanishes only there. When this
    proves nothing, the relation is solved for ``f`` (by the native
    ``solve``, within ``timeout`` seconds) unless ``solve_for_func`` is
    false (SymPy's argument of the same name), and every solution must be
    checked: the solution is substituted and the residual simplified.

    ``True`` when a residual simplifies to zero, ``False`` when it is
    shown nonzero (the residual of an explicit solution has a reliable
    nonzero value at a sample point, or the one of an implicit solution
    at a point of the relation, with the numerical checks of
    :data:`sympy_extras.settings.settings` on), ``None`` when neither is
    shown, or when the residual vanishes for the positive ``x`` only
    (``y = x**2/2`` for ``y' = sqrt(x**2)``): SymPy's ``checkodesol`` answers ``False`` there, for correct
    solutions in ``hyper`` or Bessel functions whose residual
    ``simplify`` does not reduce (issue #25), and raises
    ``NotImplementedError`` for a relation which ``solve`` gives up on.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.ode import check_ode_solution
    >>> x, C1 = symbols('x C1')
    >>> y = Function('y')(x)
    >>> check_ode_solution(y.diff(x) - y, Eq(y, C1*exp(x)), y)
    True
    >>> check_ode_solution(y.diff(x) - y, Eq(y, C1*exp(2*x)), y)
    False
    >>> check_ode_solution(y*y.diff(x) + x, Eq(x**2 + y**2, C1), y)
    True

    Implicit relations which are not solved for ``y``:

    >>> from sympy_extras.functions import cos, sin
    >>> check_ode_solution((1 + cos(y))*y.diff(x) - 1, Eq(y + sin(y), x + C1), y)
    True
    >>> check_ode_solution((1 + cos(y))*y.diff(x) + 1, Eq(y + sin(y), x + C1), y)
    False

    A correct solution whose residual is not simplified to zero is not
    rejected (``None``); one with special functions is proved through
    their own differential equations (:mod:`.special_check`), here
    Kummer's:

    >>> from sympy_extras.functions import hyper
    >>> a = symbols('a')
    >>> print(check_ode_solution(x*y.diff(x, 2) - x*y.diff(x) - a*y, Eq(y, x*hyper((a + 1,), (2,), x)), y))
    True
    """
    found = check_ode_solution_locally(ode, solution, f, timeout, solve_for_func)
    if found is True and attempt(lambda: _fails_for_negative(ode, solution, f), _limit(timeout), native=True) is True:
        return None
    return found


def check_ode_solution_locally(ode: Equation, solution: Basic, f: AppliedUndef,
                               timeout: Optional[float] = DEFAULT_TIMEOUT, solve_for_func: bool = True
                               ) -> Optional[bool]:
    """:func:`check_ode_solution` on the positive independent variables:
    the proofs take the symbols positive (``sqrt(x**2)`` for ``x``), and
    ``True`` is not withdrawn when the residual is nonzero at a negative
    one. This is what the solvers ask of their candidates, whose roots and
    logarithms choose a branch."""
    limit = _limit(timeout)
    found = attempt(lambda: _checkodesol(ode, solution, f, limit, solve_for_func), limit, native=True)
    return found if isinstance(found, bool) else None


def _fails_for_negative(ode: Equation, solution: Basic, func: AppliedUndef) -> bool:
    """Whether the residual of a solution proved for ``x > 0`` has a
    reliable nonzero value at a negative ``x`` (the other symbols
    positive). (The bug: ``y = x**2/2`` was said to solve ``y' =
    sqrt(x**2)``, which it does for ``x >= 0`` only.)"""
    if not settings.numerical_checks:
        return False
    x = func.args[0]
    equation = _as_zero(ode)
    if not isinstance(x, Symbol) or x.is_nonnegative is True:
        return False
    if not isinstance(solution, Eq):
        value = _expr(solution)
    elif solution.lhs == func and not solution.rhs.has(func):
        value = _expr(solution.rhs)
    elif solution.rhs == func and not solution.lhs.has(func):
        value = _expr(solution.lhs)
    else:
        relation = _expr(solution.lhs) - _expr(solution.rhs)
        if relation.has(Order):
            return False
        implicit = _derivatives_substituted(equation, _ZERO, relation, func, x, ode_order(equation, func), None)
        return implicit is not None and _off_the_relation(implicit, relation, func, x, True) is False
    if value.has(Order):
        return False
    residual = _sub_func_doit(equation, func, value)
    if residual.has(Derivative) or any(isinstance(a, AppliedUndef) for a in preorder_traversal(residual)):
        return False
    terms = list(residual.args) if isinstance(residual, Add) else [residual]
    symbols = sorted((s for s in residual.free_symbols if isinstance(s, Symbol)), key=lambda s: s.name)
    rng = random.Random(str(residual))
    for _ in range(_RELATION_SAMPLES):
        point: dict[Symbol, Expr] = {s: Rational(rng.randint(3, 19), 4)*(-1 if s == x else 1) for s in symbols}
        try:
            r = reliable_complex(residual, 30, point)
            sizes = [reliable_complex(t, 30, point) for t in terms]
        except _CHECK_FAILURES:
            continue
        if r is None or any(z is None for z in sizes):
            continue
        if abs(r) > 1e-12*max([1.0] + [abs(z) for z in sizes if z is not None]):
            return True
    return False


def _nonzero_residual(residual: Expr, x: Symbol) -> Optional[bool]:
    """``False`` when the residual of an explicit solution has a reliable
    nonzero value at a sample point of ``x > 0`` (the numerical checks on),
    ``None`` otherwise: the verdict of :func:`_checkodesol` when the
    residual is not simplified to zero."""
    if not settings.numerical_checks:
        return None
    from sympy_extras.core.relational import Gt
    from sympy_extras.integrals.conditions import numerical_verdict
    try:
        verdict = numerical_verdict(residual, _ZERO, None, Gt(x, _ZERO))
    except _CHECK_FAILURES:
        return None
    return False if verdict is False else None


def _checkodesol(ode: Equation, solution: Basic, func: AppliedUndef, timeout: Optional[float],
                 solve_for_func: bool) -> Optional[bool]:
    if len(func.args) != 1 or not isinstance(func.args[0], Symbol):
        raise ValueError("func must be a function of one variable, not %s" % (func,))
    x = func.args[0]
    lhs_ode, rhs_ode = (_expr(ode.lhs), _expr(ode.rhs)) if isinstance(ode, Eq) else (ode, _ZERO)
    if isinstance(solution, Eq):
        sol_lhs, sol_rhs = _expr(solution.lhs), _expr(solution.rhs)
        if sol_rhs == func:
            sol_lhs, sol_rhs = sol_rhs, sol_lhs
    else:
        sol_lhs, sol_rhs = func, _expr(solution)
    order = ode_order(lhs_ode - rhs_ode, func)
    solved = sol_lhs == func and not sol_rhs.has(func)
    if solved:
        by_cases = _piecewise_verdict(lhs_ode - rhs_ode, sol_rhs, func, x, timeout)
        if not isinstance(by_cases, _NotCases):
            return by_cases
        # (ODE round, task OC) an equation with jumps or point masses in x: the check in the sense of
        # distributions, across the jumps (the bug: a Piecewise solution which jumps where the equation
        # does not allow it was proved branch by branch)
        from .distributional import distributional_check, has_steps
        if has_steps(lhs_ode - rhs_ode, x):
            verdict = distributional_check(lhs_ode - rhs_ode, sol_rhs, func)
            if verdict is not None:
                return verdict
    relation = sol_lhs - sol_rhs
    implicit: Optional[Expr] = None
    if not solved and not relation.has(Order):
        # an implicit relation: the derivatives of the relation
        # substituted decide every branch at once; the residual is
        # sampled on the relation first (cheap: a wrong relation is not
        # handed to simplify, nor solved), then simplified, reduced
        # modulo the relation when it vanishes only there (y' = C for
        # y = C*x)
        implicit = _derivatives_substituted(lhs_ode, rhs_ode, relation, func, x, order, timeout)
        if implicit is not None:
            if _off_the_relation(implicit, relation, func, x) is False:
                return False
            if _zero_residual(implicit, func):
                return True
            reduced = _modulo_relation(implicit, relation, func, x, lhs_ode - rhs_ode)
            if reduced is not None and _zero_residual(reduced, func):
                return True
    if solve_for_func and not solved:
        values = _solved_for(relation, func, timeout)
        if values:
            verdicts = [_checkodesol(ode, Eq(func, value), func, timeout, False) for value in values]
            if any(v is False for v in verdicts):
                return False
            if all(v is True for v in verdicts):
                return True
        # SymPy's solve gives up, finds no solution, or the branches are
        # not all proved: the passes on the relation itself
    if sol_lhs.has(Order) or sol_rhs.has(Order):
        # a truncated series: SymPy compares the orders of the terms
        return None
    s: Optional[Expr] = None
    residual: Optional[Expr] = None
    # first pass: the solution substituted into the equation
    if sol_lhs == func:
        residual = _sub_func_doit(lhs_ode - rhs_ode, func, sol_rhs)
        # the normal forms first (the bug: the residual of the solution of an Euler equation at a
        # resonance of its parameters, x**2 times powers of x with symbolic exponents, took simplify 20
        # seconds, more than the budget of the cases, which were then missing)
        if not residual.has(Derivative) and proved_identically_zero(residual, _QUICK_PROOF_SECONDS):
            return True
        # and with the symbols positive, as the residual of the derivatives substituted is (the
        # bug: y = (C1 + exp(3*x/2)/3)**2*exp(-x), the Bernoulli solution of y' + y = sqrt(y)*exp(x)
        # where C1 + exp(3*x/2)/3 > 0, was not proved, sqrt((C1 + exp(3*x/2)/3)**2*exp(-x)) left as
        # it is, and solve_ode returned no solution)
        if not residual.has(Derivative) and proved_identically_zero(posify(residual)[0], _QUICK_PROOF_SECONDS):
            return True
        # (ODE round, task OD) the special functions differentiated by their own equations: the
        # derivatives of hyper, whitw, legendre, ... are functions of shifted parameters, which simplify
        # does not reduce (the solutions of Kummer's equation were all rejected)
        from .special_check import solves_by_special_odes
        if solves_by_special_odes(lhs_ode - rhs_ode, func, sol_rhs, _QUICK_PROOF_SECONDS):
            return True
        substituted = besselsimp(residual)
        simplified = simplify(substituted.rewrite(Exp))
        s = expand(simplified, force=True) if simplified != 0 else _ZERO
        if s == 0:
            return True
    # second pass: the n-th derivatives equal (an exact equation)
    s = simplify(trigsimp(diff(sol_lhs, x, order) - diff(sol_rhs, x, order)) - trigsimp(lhs_ode) + trigsimp(rhs_ode))
    if s == 0:
        return True
    if not solved:
        # the third pass (the derivatives of the relation substituted)
        # was the first one
        return None
    # third pass: the derivatives of the solution substituted, from the
    # highest down
    derived = _derivatives_substituted(lhs_ode, rhs_ode, relation, func, x, order, timeout)
    if derived is not None and _zero_residual(derived, func):
        return True
    return None if residual is None else _nonzero_residual(residual, x)


class _NotCases:
    """The marker of :func:`_piecewise_verdict` for a solution which is
    not a set of cases in the parameters."""


_NOT_CASES: Final = _NotCases()


def _piecewise_verdict(equation: Expr, rhs: Expr, func: AppliedUndef, x: Symbol,
                       timeout: Optional[float]) -> Union[Optional[bool], _NotCases]:
    """The verdict on an explicit solution with cases in the parameters
    (a ``Piecewise`` whose conditions are free of ``x``), branch by
    branch. The branches used on open sets of the parameters (up to the
    first whose condition is ``True`` or made of ``Ne`` only) must solve
    the equation identically; at each point named by a condition
    (``Eq(k, 3)``, or the ``Ne(k, 3)`` which a later branch takes over),
    the branch whose condition holds there first is checked against the
    equation at the point (the ``True`` after ``Ne(k, 3)`` is the value
    at ``k = 3``). ``_NOT_CASES`` when the solution is not such a set of
    cases or a branch is not proved (the residual of the whole is tried
    then).

    The residual of the whole ``Piecewise`` is not simplified to zero:
    the valid ``x**(3 - k)*(C1 + Piecewise((x**(k - 3)/(k - 3), Ne(k, 3)),
    (log(x), True)))`` of ``x*y' + (k - 3)*y = 1`` was not proved and
    ``solve_ode`` returned an implicit solution undefined at ``k = 3``."""
    if not any(isinstance(node, Piecewise) for node in preorder_traversal(rhs)):
        return _NOT_CASES
    folded = piecewise_fold(rhs)
    if not isinstance(folded, Piecewise):
        return _NOT_CASES
    pairs = [(pair.expr, pair.cond) for pair in folded.args]
    # (branch, point) to check; the point {} is the equation itself
    checks: list[tuple[Expr, Point]] = []
    points: list[Point] = []
    generic_full = False
    for branch, condition in pairs:
        if condition.has(x) or condition.has(func):
            return _NOT_CASES
        disjuncts = condition.args if isinstance(condition, Or) else (condition,)
        named = [condition_point(d) for d in disjuncts]
        if all(point is not None and point for point in named):
            points.extend(point for point in named if point is not None and point not in points)
            continue
        if len(disjuncts) > 1:
            return _NOT_CASES
        parts = condition.args if isinstance(condition, And) else (condition,)
        only_ne = True
        for part in parts:
            if isinstance(part, Ne):
                point = condition_point(not_(part))
                if point is None or not point:
                    return _NOT_CASES
                if point not in points:
                    points.append(point)
            elif part != true:
                only_ne = False
        if not generic_full:
            checks.append((branch, {}))
            generic_full = only_ne
    if not generic_full:
        # the branches may leave an open set of the parameters out
        return _NOT_CASES
    for point in points:
        rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
        used: Optional[Expr] = None
        for branch, condition in pairs:
            holds = condition._xreplace_evaluated(rule)
            if isinstance(holds, BooleanTrue):
                used = branch
                break
            if not isinstance(holds, BooleanFalse):
                return _NOT_CASES
        if used is None:
            return _NOT_CASES
        checks.append((used, point))
    verdicts: list[Optional[bool]] = []
    for branch, point in checks:
        rule = {s: v for s, v in point.items()}
        at = _replaced(equation, rule) if point else equation
        value = _replaced(branch, rule) if point else branch
        if at.has(nan) or value.has(nan) or at.has(zoo) or value.has(zoo):
            return _NOT_CASES
        verdicts.append(_checkodesol(at, Eq(func, value), func, timeout, False))
    if any(v is False for v in verdicts):
        return False
    return True if verdicts and all(v is True for v in verdicts) else _NOT_CASES


def _derivatives_substituted(lhs_ode: Expr, rhs_ode: Expr, relation: Expr, func: AppliedUndef, x: Symbol,
                             order: int, timeout: Optional[float]) -> Optional[Expr]:
    """The residual of the equation with the derivatives of ``func`` up
    to ``order`` replaced by their values from the derivatives of the
    relation ``relation = 0`` (``func`` itself too when the relation is
    ``func - g(x)``), ``None`` when the first derivative of the relation
    is not solved for ``f'``."""
    diffsols: dict[int, Expr] = {}
    if relation.has(func) and not relation.has(Derivative):
        explicit = _linear_solution(relation, func)
        if explicit is not None and not explicit[0].has(func):
            diffsols[0] = explicit[0]
    for i in range(1, order + 1):
        if i == 1:
            sdf = _linear_solution(diff(relation, x), diff(func, x)) or _solved_for(diff(relation, x),
                                                                                   diff(func, x), timeout)
            if sdf is None or not sdf:
                return None
            diffsols[i] = sdf[0]
        else:
            diffsols[i] = diff(diffsols[i - 1], x)
    lhs, rhs = lhs_ode, rhs_ode
    lowest = 0 if 0 in diffsols else 1
    for i in range(order, lowest - 1, -1):
        target = diff(func, x, i) if i else func
        lhs = _sub_func_doit(lhs, target, diffsols[i])
        rhs = _sub_func_doit(rhs, target, diffsols[i])
    return lhs - rhs


def _zero_residual(residual: Expr, func: AppliedUndef) -> bool:
    """Whether ``simplify`` proves the residual zero, as SymPy's
    ``checkodesol`` does: the residual, then its numerator with ``func``
    positive."""
    # SymPy simplifies Eq(lhs, rhs) after every substitution; once, after
    # the last one, decides the same (the native simplify is slower);
    # the partial derivatives of undefined functions are written in one form
    if simplify(UndefinedPartials().forward(residual)) == 0:
        return True
    num = trigsimp(residual.as_numer_denom()[0])
    dummy = Dummy('func')
    num = _replaced(num, {func: dummy})
    positive, reps = posify(num)
    return _replaced(_replaced(simplify(positive), reps), {dummy: func}) == 0


def _linear_variable(relation: Expr, candidates: Sequence[Symbol]) -> Optional[tuple[Symbol, Expr]]:
    """The first of ``candidates`` in which ``relation`` is linear, with
    its value from ``relation = 0``, ``None`` when there is none."""
    for v in candidates:
        if not relation.has(v):
            continue
        a = diff(relation, v)
        if a == 0 or a.has(v):
            continue
        return v, _normal(-relation.subs(v, _ZERO)/a)
    return None


def _constants_first(relation: Expr, ode: Expr, x: Symbol, last: Sequence[Symbol]) -> list[Symbol]:
    """The symbols of the relation other than ``x`` and ``last``: its
    constants (the symbols not in ``ode``) first, then the parameters of
    the equation, then ``last``."""
    names = sorted((s for s in relation.free_symbols if isinstance(s, Symbol) and s != x and s not in last),
                   key=lambda s: s.name)
    taken = ode.free_symbols
    return [s for s in names if s not in taken] + [s for s in names if s in taken] + list(last)


def _modulo_relation(residual: Expr, relation: Expr, func: AppliedUndef, x: Symbol, ode: Expr) -> Optional[Expr]:
    """The residual with a constant of the relation (a symbol in which
    the relation is linear, not in the equation) replaced by its value
    from the relation, ``None`` when there is none in the residual."""
    if relation.has(Derivative):
        return None
    y = Dummy('y')
    F = _replaced(relation, {func: y})
    constants = [s for s in _constants_first(F, ode, x, []) if s not in ode.free_symbols]
    found = _linear_variable(F, constants)
    if found is None or not residual.has(found[0]):
        return None
    v, value = found
    return _replaced(residual, {v: _replaced(value, {y: func})})


#: the points of the relation at which the residual of an implicit
#: solution is evaluated
_RELATION_SAMPLES = 4


def _off_the_relation(residual: Expr, relation: Expr, func: AppliedUndef, x: Symbol,
                      negative: bool = False) -> Optional[bool]:
    """``False`` when the residual of an implicit solution has a reliable
    nonzero value at a point of the relation, ``None`` otherwise (the
    numerical checks off, no point found, or zero at every point).

    The points have positive rational coordinates (``x``, ``f``, the
    constants and the parameters) except one symbol in which the
    relation is linear, a constant by preference, whose value is taken
    from the relation, real (and positive for ``x`` and ``f``); the
    derivative of the relation in ``f`` is real and nonzero there (``x``
    is negative instead with ``negative``), so
    that the relation defines a solution through the point, whose
    derivatives are the ones substituted into the residual. The terms of
    the residual must be real at the point, so that no branch cut of a
    logarithm or a root separates it from the real solutions."""
    if not settings.numerical_checks or residual.has(Derivative) or relation.has(Derivative):
        return None
    y = Dummy('y')
    R = _replaced(residual, {func: y})
    F = _replaced(relation, {func: y})
    if any(isinstance(a, AppliedUndef) for a in preorder_traversal(R)):
        return None
    found = _linear_variable(F, _constants_first(F, R, x, [x, y]))
    if found is None:
        return None
    v, value = found
    on_relation = _replaced(R, {v: value})
    slope = _replaced(diff(F, y), {v: value})
    terms = list(on_relation.args) if isinstance(on_relation, Add) else [on_relation]
    symbols = sorted((s for s in R.free_symbols | F.free_symbols if isinstance(s, Symbol) and s != v),
                     key=lambda s: s.name)
    rng = random.Random(str((residual, relation)))
    for _ in range(_RELATION_SAMPLES):
        point: dict[Symbol, Expr] = {s: Rational(rng.randint(3, 19), 4)*(-1 if negative and s == x else 1)
                                     for s in symbols}
        try:
            v0 = reliable_complex(value, 30, point)
            if v0 is None or v0.imag != 0 or (v in (x, y) and not (-v0.real if negative and v == x else v0.real) > 0):
                continue
            d = reliable_complex(slope, 30, point)
            r = reliable_complex(on_relation, 30, point)
            if d is None or d == 0 or d.imag != 0 or r is None:
                continue
            scale = 1.0
            for t in terms:
                z = reliable_complex(t, 30, point)
                if z is None or z.imag != 0:
                    # a complex value: a branch of a logarithm or of a
                    # root may be the reason
                    scale = 0.0
                    break
                scale = max(scale, abs(z))
        except _CHECK_FAILURES:
            continue
        if scale > 0 and abs(r) > 1e-12*scale:
            return False
    return None


def _verified(ode: Equation, candidate: Eq, y: AppliedUndef, timeout: Optional[float]) -> bool:
    return check_ode_solution_locally(ode, candidate, y, timeout) is True


# ---------------------------------------------------------------------------
# the solvers

def _solve_reduced(ode: Equation, y: AppliedUndef, reduction: ReducedODE, check: bool,
                   timeout: Optional[float]) -> list[Eq]:
    """Solve the reduced equation and go back to the original variables."""
    jets = JetSpace([y])
    ysym = jets.u[0]
    rsym, v = reduction.variable, reduction.v
    n = jets.order(jets.to_jet(_as_zero(ode)))
    v_solutions: list[Expr]
    if n == 1:
        v_solutions = [v - reduction.ode]
    else:
        sols = _dsolve(reduction.ode, v, timeout)
        if sols is None:
            return []
        v_solutions = [_expr(s.rhs) for s in sols if s.lhs == v]
    results: list[Eq] = []
    for V in v_solutions:
        S_r = _quadrature(V, rsym, timeout)
        taken = S_r.free_symbols | _as_zero(ode).free_symbols
        [C] = _constants(taken, 1)
        lhs, rhs = reduction.s, S_r.subs(rsym, reduction.r) + C
        candidates: list[Eq] = []
        for value in _solve(lhs - rhs, ysym, timeout):
            candidates.append(Eq(y, value.subs(ysym, y)))
        if not candidates:
            candidates.append(Eq(lhs.subs(ysym, y), rhs.subs(ysym, y)))
        for candidate in candidates:
            if check and not _verified(ode, candidate, y, timeout):
                continue
            results.append(candidate)
    return results


def _integro_differential(ode: Equation, y: AppliedUndef) -> bool:
    """Whether ``y`` occurs inside an integral of the equation: a
    functional of ``y``, which the symmetries would take for a parameter
    (the bug, sympy/sympy#32046 DF3: ``y' = Integral(y, (x, 0, 1))`` gave
    ``x = C1 + Integral(y'/Integral(y, (x, 0, 1)), x)``, a family of which
    only ``C1 = -1/2`` solves the equation)."""
    from sympy_extras.integrals.integral import Integral
    return any(isinstance(g, AppliedUndef) and g.func == y.func
               for i in _as_zero(ode).atoms(Integral) for g in i.atoms(AppliedUndef))


def _branch_equations(ode: Equation, y: AppliedUndef) -> Optional[list[Expr]]:
    """The branches ``y^(n) - g_k = 0`` of an equation which is not linear
    in its leading derivative ``y^(n)``, from its solutions ``g_k`` for
    it; ``None`` when it is linear in it (a single branch) or when no
    solution for it is found."""
    jets = JetSpace([y])
    eq = jets.to_jet(_as_zero(ode))
    n = jets.order(eq)
    if n == 0 or _linear_leading(jets, eq) is not None:
        return None
    leading = jets.jet(0, (n,))
    if leading not in eq.free_symbols:
        return None
    try:
        values = _solve_for(eq, leading)
    except _FAILURES:
        return None
    values = [value for value in values if not _not_a_branch(eq, leading, value)]
    if not values:
        return None
    return [jets.from_jet(leading - value) for value in values]


def _not_a_branch(eq: Expr, leading: Symbol, value: Expr) -> bool:
    """Whether ``value`` is shown not to solve ``eq = 0`` for ``leading``:
    a reliable nonzero residual at two points of positive coordinates (a
    candidate of ``solve`` which squaring brought in)."""
    if not settings.numerical_checks:
        return False
    residual = _replaced(eq, {leading: value})
    symbols = sorted((v for v in residual.free_symbols if isinstance(v, Symbol)), key=lambda v: v.name)
    rng = random.Random(str(residual))
    for _ in range(2):
        point: dict[Symbol, Expr] = {v: Rational(rng.randint(3, 19), 4) for v in symbols}
        try:
            r = reliable_complex(residual, 30, point)
        except _CHECK_FAILURES:
            return False
        if r is None or abs(r) < 1e-12:
            return False
    return True


def _covers(ode: Equation, branch: Expr, solution: Eq, y: AppliedUndef) -> bool:
    """Whether the ``solution`` of ``ode`` solves its ``branch`` on a
    region: a residual reliably zero at three at least of twelve real
    sample points of the variable, the constants and the parameters (an
    implicit solution through its explicit forms, when it has them)."""
    if not settings.numerical_checks:
        return False
    if solution.lhs != y:
        from .implicit_forms import explicit_forms
        forms = [form for form in explicit_forms(ode, [solution], y) if form != solution]
        return any(_covers(ode, branch, form, y) for form in forms)
    rhs = _expr(solution.rhs)
    if rhs.has(y):
        return False
    rule: dict[Basic, Basic] = {}
    for d in branch.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == y:
            rule[d] = rhs.diff(*d.variable_count)
    residual = _expr(branch.xreplace(rule).subs(y, rhs))
    symbols = sorted((v for v in residual.free_symbols if isinstance(v, Symbol)), key=lambda v: v.name)
    rng = random.Random(str(residual))
    zeros = 0
    for _ in range(12):
        point: dict[Symbol, Expr] = {v: Rational(rng.randint(-19, 19), 4) for v in symbols}
        try:
            r = reliable_complex(residual, 30, point)
        except _CHECK_FAILURES:
            continue
        if r is not None and abs(r) < 1e-12:
            zeros += 1
    return zeros >= 3


def _branch_solutions(ode: Equation, y: AppliedUndef, branches: list[Expr], degree: int, check: bool,
                      timeout: Optional[float], special_values: bool) -> list[Eq]:
    """The solutions of an equation which is not linear in its leading
    derivative: those of each of its branches (:func:`_branch_equations`)
    which solve the equation, ``[]`` when a branch gives none; a branch
    which a solution of another one solves is not solved again (the bug,
    sympy/sympy#32046 DF4: the reduction kept the first root of the
    leading derivative only, and ``y'**(3/2) + 1 = 0`` lost its family
    ``C1 + x*(-1 + sqrt(3)*I)/2``)."""
    solutions: list[Eq] = []
    for branch in branches:
        # a family of another branch which solves this one where it is real covers it (sin(C1 + x) for
        # y' = +-sqrt(1 - y**2): sin(C1 - x) would be the same family again)
        if any(_covers(ode, branch, s, y) for s in solutions):
            continue
        found = [s for s in _solve_ode(branch, y, degree, check, timeout)
                 if not check or _verified(ode, s, y, timeout)]
        if not found:
            return []
        for s in found:
            if s not in solutions:
                solutions.append(s)
    if special_values:
        cased = solution_cases(solutions, ode, y, lambda at: dsolve_lie(at, y, degree, (), None, check, timeout))
        if cased is not None:
            return cased
    return solutions


def dsolve_lie(ode: Equation, y: AppliedUndef, degree: int = 2, basis: Sequence[Expr] = (),
               symmetries_: Optional[Sequence[Symmetry]] = None, check: bool = True,
               timeout: Optional[float] = DEFAULT_TIMEOUT, special_values: bool = True) -> list[Eq]:
    """Solve an ordinary differential equation through its point
    symmetries.

    The symmetries are computed with a polynomial ansatz of the given
    ``degree`` (times the functions of ``basis``; when no symmetry is found
    the functions occurring in the equation are tried as well) unless
    given; each is used to reduce the order of the equation, the reduced
    equation is solved by SymPy's ``dsolve`` and the solutions are
    written in the original variables. With ``check`` only the solutions
    verified by :func:`check_ode_solution` are returned. Every step handed
    to SymPy is abandoned after ``timeout`` seconds (by default the
    ``timeout`` of :data:`sympy_extras.settings.settings`). With
    ``special_values``, explicit general solutions get cases for the
    isolated values of the parameters at which they are undefined or no
    longer general, as in :func:`solve_ode`.

    An equation which is not linear in its leading derivative is solved
    for it, and each branch ``y^(n) = g_k`` on its own: the solutions are
    those of all the branches which solve the equation, ``[]`` when a
    branch has none, a branch which a family of another one solves where
    it is real being left out (``sin(C1 + x)`` solves both branches of
    ``y'**2 + y**2 = 1``; ``y'**(3/2) + 1 = 0`` has the two families ``y = C1 +
    x*(-1 -+ sqrt(3)*I)/2``; a single branch would be an incomplete
    answer). An equation with ``y`` inside an integral (an
    integro-differential equation) gives ``[]``: the integral is no
    parameter.

    Examples
    ========

    >>> import sympy_extras.interop  # SymPy's dsolve, solve and integrate (the *_of_core functions)
    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.ode import dsolve_lie
    >>> x = symbols('x')
    >>> y = Function('y')(x)
    >>> dsolve_lie(y.diff(x, 2) - y.diff(x)**2/y - y.diff(x)/x, y)
    [Eq(y(x), exp(C1*x**2/2 + C2))]
    """
    if symmetries_ is None:
        aside = Aside([ode, y] + list(basis))
        if aside.clashing:
            return aside.back(dsolve_lie(aside.out(ode), aside.out(y), degree, [aside.out(b) for b in basis], None,
                                         check, timeout, special_values))
    if _integro_differential(ode, y):
        return []
    limit = _limit(timeout)
    if symmetries_ is None:
        branches = _branch_equations(ode, y)
        if branches is not None:
            return _branch_solutions(ode, y, branches, degree, check, limit, special_values)
    syms: list[Symmetry]
    if symmetries_ is None:
        syms = ode_symmetries(ode, y, degree=degree, basis=basis)
        if not syms and not basis:
            jets = JetSpace([y])
            natural = _natural_basis(jets.to_jet(_as_zero(ode)), jets.x[0], jets.u[0])
            if natural:
                syms = ode_symmetries(ode, y, degree=degree, basis=natural)
    else:
        syms = list(symmetries_)
    solutions: list[Eq] = []
    for sym in syms:
        reduction = reduce_order(ode, y, sym, limit)
        if reduction is None:
            continue
        for sol in _solve_reduced(ode, y, reduction, check, limit):
            if sol not in solutions:
                solutions.append(sol)
        if solutions:
            break
    if special_values and symmetries_ is None:
        cased = solution_cases(solutions, ode, y, lambda at: dsolve_lie(at, y, degree, basis, None, check, limit))
        if cased is not None:
            return cased
    return solutions


def solve_ode(ode: Equation, y: AppliedUndef, degree: int = 2, check: bool = True,
              timeout: Optional[float] = DEFAULT_TIMEOUT, special_values: bool = True,
              ics: Optional[ConditionsLike] = None, explicit: bool = True) -> list[Eq]:
    """Solve an ordinary differential equation with SymPy's ``dsolve``
    and, when that fails or takes more than ``timeout`` seconds, with the
    first order solvers of the package for an equation of first order
    (:func:`~sympy_extras.solvers.first_order.dsolve_first_order`: the
    Riccati, Abel and Chini classes and the Prelle–Singer procedure), by
    the reductions of a nonlinear equation of order two or more
    (:func:`~sympy_extras.solvers.nonlinear_ode.reduced_solutions`: the
    variables missing, first integrals, inversion and scaling) and
    through its point symmetries (:func:`dsolve_lie`).

    With ``special_values``, each explicit general solution of an
    equation with parameters (each branch ``y = +-sqrt(...)`` of one with
    several) gets a case of its own, first, for each
    isolated value of the parameters at which it is undefined (the
    resonance of ``y' - k*y = exp(x)`` at ``k = 1``) or no longer general
    (the repeated characteristic root of ``y'' - (a + b)*y' + a*b*y = 0``
    at ``a = b``, where the Wronskian of the fundamental system vanishes);
    the equation is solved again at the point and the solution there is
    checked (:mod:`sympy_extras.solvers._special_values`). A single
    implicit solution ``Eq(F, G)`` of a first order equation becomes
    ``Eq(F - G with cases, 0)`` for the values at which the relation is
    undefined. A point where the order of the equation drops gets no
    case.

    ``ics`` gives initial or boundary conditions as SymPy's ``dsolve``
    takes them, ``{y(0): 1, y(x).diff(x).subs(x, 0): 0}`` (a point may be
    ``oo``): the solutions which satisfy them are returned, with the cases
    of the parameters, by :func:`~sympy_extras.solvers.ivp.apply_conditions`
    (``[]`` when none does; ``NotImplementedError`` when they cannot be
    applied).

    An implicit solution ``F(x, y) = C1`` of a first order equation is
    replaced by its explicit branches when every branch solves the
    equation wherever it is real
    (:func:`~sympy_extras.solvers.implicit_forms.explicit_forms`; see
    ``docs/conventions.md``, "Implicit solutions made explicit"); with
    ``explicit=False`` the relations are returned as they are (a first
    integral, as the orbits of
    :func:`~sympy_extras.solvers.ode_systems.solve_ode_system` want them).

    An equation in which ``y`` appears at another argument than ``x``
    (``y(1)``, ``y(x - 1)``, ``Subs(y(x).diff(x), x, 0)``: a functional,
    delay or boundary value equation) is not an ordinary differential
    equation the solvers take: ``[]`` (no solution found) is returned,
    not a family in which ``y(1)`` stands for a coefficient (see
    ``docs/conventions.md``, "The unknown at another argument"). A
    substitution which gives a derivative at ``x``, ``Subs(Derivative(y(s),
    s), s, x)``, is done first.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.ode import solve_ode
    >>> x, k = symbols('x k')
    >>> y = Function('y')(x)
    >>> solve_ode(y.diff(x) - k*y - exp(x), y)
    [Eq(y(x), Piecewise(((C1 + x)*exp(x), Eq(k, 1)), (C1*exp(k*x) - exp(x)/(k - 1), True)))]
    >>> solve_ode(y.diff(x) - k*y - exp(x), y, ics={y.subs(x, 0): 0})
    [Eq(y(x), Piecewise((x*exp(x), Eq(k, 1)), ((-exp(x) + exp(k*x))/(k - 1), True)))]
    >>> solve_ode(y.diff(x, 2) + y - y.subs(x, 1), y)
    []
    """
    # (sympy/sympy#32046 DD9) a derivative written as a substitution, Subs(Derivative(y(s), s), s, x), done
    ode = _substitutions_done(ode)
    if ics is not None:
        from .ivp import apply_conditions
        return apply_conditions(solve_ode(ode, y, degree, check, timeout, special_values, explicit=explicit), ode,
                                y, ics, _limit(timeout), special_values)
    # (sympy/sympy#32046 DD4) the unknown at another argument, y(1), y(x - 1), Subs(y', x, 0): a functional,
    # delay or boundary value equation, which the solvers took for an ODE with y(1) a coefficient (the bug:
    # C1*sin(x) + C2*cos(x) + y(1) for y'' + y = y(1), which solves it only where C1*sin(1) + C2*cos(1) = 0)
    if at_other_arguments(ode, y):
        return []
    # (the bug: y' = C1*y + x lost its case C1 = 0, a symbol C1 being taken
    # for a constant of the solution)
    aside = Aside([ode, y])
    if aside.clashing:
        return aside.back(solve_ode(aside.out(ode), aside.out(y), degree, check, timeout, special_values,
                                    explicit=explicit))
    limit = _limit(timeout)
    from .first_order import completed_solutions
    found = completed_solutions(ode, _solve_ode(ode, y, degree, check, limit), y, explicit)
    if special_values:
        cased = solution_cases(found, ode, y, lambda at: solve_ode(at, y, degree, check, limit, explicit=explicit))
        if cased is not None:
            return cased
    return found


def _solve_ode(ode: Equation, y: AppliedUndef, degree: int, check: bool, timeout: Optional[float],
               depth: int = 0) -> list[Eq]:
    found = _dsolve(ode, y, timeout) or []
    # ``check`` applies to this branch as well as to the fallback: SymPy's
    # dsolve returns truncated series (with an O term), answers carrying
    # nan, and outright non-solutions -- a spurious sign branch, a family
    # holding for two values of the constant only (sympy-extras#40). What
    # the check rejects is not returned, and the same answer written
    # twice is returned once.
    accepted: list[Eq] = []
    for candidate in found:
        if candidate in accepted or candidate.has(Order, nan) or _has_foreign(candidate, 'Order'):
            continue
        if check and not _verified(ode, candidate, y, timeout):
            continue
        accepted.append(candidate)
    if accepted:
        return accepted
    first = _first_order_solutions(ode, y, check, timeout)
    if first:
        return first
    # the reductions of nonlinear equations of order two and more (depth: their nesting)
    from .nonlinear_ode import reduced_solutions
    reduced = reduced_solutions(ode, y, check, timeout, depth)
    if reduced:
        return reduced
    return dsolve_lie(ode, y, degree=degree, check=check, timeout=timeout, special_values=False)


def at_other_arguments(e: Basic, y: AppliedUndef) -> bool:
    """Whether the unknown function ``y`` appears in ``e`` at other
    arguments than its own (``y(1)``, ``y(x - 1)``, ``Subs(y'(x), x, 0)``):
    then ``e`` is no ordinary differential equation in ``y``.

    >>> from sympy_extras.core import Function, Subs, symbols
    >>> from sympy_extras.solvers.ode import at_other_arguments
    >>> x = symbols('x')
    >>> f = Function('f')
    >>> at_other_arguments(f(x).diff(x) - f(x), f(x)), at_other_arguments(f(x).diff(x) - f(1), f(x))
    (False, True)
    >>> at_other_arguments(f(x).diff(x) - Subs(f(x).diff(x), x, 0), f(x))
    True
    """
    for node in preorder_traversal(e):
        if isinstance(node, AppliedUndef) and node.func == y.func and node != y:
            return True
        if isinstance(node, Subs) and any(isinstance(a, AppliedUndef) and a.func == y.func
                                          for a in preorder_traversal(node.expr)):
            return True
    return False


def _substitutions_done(ode: Equation) -> Equation:
    """The equation with every substitution ``Subs`` done which
    ``doit`` removes (``Subs(Derivative(y(s), s), s, x)`` is ``y'(x)``;
    the bug: it was taken for a function of order 0, and ``[]`` was
    returned for ``Subs(Derivative(y(s), s), s, x) - y(x)``)."""
    sides = [ode.lhs, ode.rhs] if isinstance(ode, Eq) else [ode]
    rule: dict[Basic, Basic] = {}
    for side in sides:
        for node in preorder_traversal(side):
            if isinstance(node, Subs) and node not in rule:
                done = node.doit()
                if not any(isinstance(n, Subs) for n in preorder_traversal(done)):
                    rule[node] = done
    if not rule:
        return ode
    if isinstance(ode, Eq):
        return Eq(_replaced(_expr(ode.lhs), rule), _replaced(_expr(ode.rhs), rule))
    return _replaced(ode, rule)


def _has_foreign(e: Basic, name: str) -> bool:
    """Whether ``e`` has a wrapped SymPy node of the class ``name``."""
    return any(node._is_foreign_node() and node._compare_name() == name for node in preorder_traversal(e))


def _first_order(ode: Equation, y: AppliedUndef, check: bool, timeout: Optional[float]) -> Optional[Eq]:
    """The first solution of a first order equation by the first order
    solvers (:func:`_first_order_solutions`), ``None`` when there is none."""
    found = _first_order_solutions(ode, y, check, timeout)
    return found[0] if found else None


def _first_order_solutions(ode: Equation, y: AppliedUndef, check: bool, timeout: Optional[float]) -> list[Eq]:
    """The solutions of a first order equation by the first order solvers
    (:func:`~sympy_extras.solvers.first_order.first_order_solutions`:
    explicit or implicit ``Eq``; a parametric solution is left to the
    symmetry method), verified when ``check``."""
    from .first_order import first_order_solutions
    equation = _as_zero(ode)
    orders = [max((int(n) for _, n in d.variable_count), default=0) for d in equation.atoms(Derivative)
              if isinstance(d, Derivative) and d.expr == y]
    if not orders or max(orders) != 1:
        return []
    found = attempt(lambda: first_order_solutions(ode, y), timeout, native=True) or []
    return [s for s in found if not check or _verified(ode, s, y, timeout)]
