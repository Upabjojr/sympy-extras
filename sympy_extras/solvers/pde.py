"""Partial differential equations: the solver :func:`pdsolve`, point
symmetries and similarity reductions.

:func:`pdsolve` dispatches to the methods of the modules ``pde_*``: the
method of characteristics for first order linear and quasilinear
equations and their Cauchy problems
(:mod:`~sympy_extras.solvers.pde_first_order`), Charpit's complete
integrals of nonlinear first order equations
(:mod:`~sympy_extras.solvers.charpit`), the factorisation of linear
operators with constant coefficients
(:mod:`~sympy_extras.solvers.pde_constant`), the canonical forms of second
order equations in two variables (:mod:`~sympy_extras.solvers.pde_second_order`);
separation of variables is :mod:`~sympy_extras.solvers.pde_separation`.

SymPy's :func:`sympy.solvers.pde.pdsolve` handles first order linear
equations and separation of variables. Here the point symmetries of a
partial differential equation are computed (see
:mod:`sympy_extras.solvers.lie`) and used to reduce the equation to an
ordinary differential equation for a group invariant solution
`u = \\phi(x, F(z))`, with `z` an invariant of the symmetry, which is then
handed to an ODE solver.

The module imports no SymPy: the equations, the symmetries and the
reductions are objects of the core (:mod:`sympy_extras.core`); the
reduced equation is normalised by the native polynomial factorisation,
and the solutions are verified by substitution with the native
:func:`~sympy_extras.simplify.simplify.simplify`, the characteristic
equations and the reduced equations are solved by the native classical
hints of :func:`~sympy_extras.solvers.dsolve.dsolve`, and the equations
which are not linear in the unknown by the native port of SymPy's
``solve`` (:func:`~sympy_extras.solvers.solvers.solve_equation`). The
face :mod:`sympy_extras.solvers.pde_sympy` keeps the old API on SymPy
objects.
"""
from __future__ import annotations

from typing import Final, Optional, Sequence

from sympy_extras._timeout import attempt
from sympy_extras.core.add import add
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, count_ops, diff, expand
from sympy_extras.core.numbers import ComplexInfinity, Infinity, Integer, NaN, NegativeInfinity
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import factor_list
from sympy_extras.settings import settings
from sympy_extras.simplify.simplify import simplify

from ._names import Aside, free_name, is_constant_name, names_in
from .lie import Equation, JetSpace, Symmetry, symmetries, _as_zero, _polynomial_terms, _replaced
from .undefinedpartials import UndefinedPartials

__all__ = ['pde_symmetries', 'similarity_reduction', 'pdsolve_lie', 'Reduction', 'check_pde_solution', 'pdsolve']

#: the default ``timeout`` argument: the value of
#: :data:`sympy_extras.settings.settings.timeout` at call time
DEFAULT_TIMEOUT = -1.0


def _limit(timeout: Optional[float]) -> Optional[float]:
    """The time limit to use: the global setting for the default marker."""
    return settings.timeout if timeout == DEFAULT_TIMEOUT else timeout


def pde_symmetries(pde: Equation, u: AppliedUndef, degree: int = 2,
                   basis: Sequence[Expr] = (), superposition: bool = False) -> list[Symmetry]:
    """The point symmetries of a partial differential equation with
    polynomial infinitesimals of total degree at most ``degree``.

    See :func:`sympy_extras.solvers.lie.symmetries`; here the symmetries
    which only add solutions of a linear equation are dropped by default,
    and the symmetries are sorted by the number of operations.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.pde import pde_symmetries
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> heat = u.diff(t) - u.diff(x, 2)
    >>> for X in pde_symmetries(heat, u, degree=3):
    ...     print(X.generator())
    u*d/du
    d/dt
    d/dx
    x*d/dx + 2*t*d/dt
    t*d/dx - u*x/2*d/du
    t*x*d/dx + t**2*d/dt + (-t*u/2 - u*x**2/4)*d/du
    """
    found = symmetries(pde, u, degree=degree, basis=basis, superposition=superposition)
    return sorted(found, key=_simplicity)


def _simplicity(sym: Symmetry) -> tuple[int, str]:
    ops = count_ops(list(sym.xi) + list(sym.eta))
    if not isinstance(ops, Integer):
        raise TypeError("expected an integer, got %s" % (ops,))
    return (ops.p, str(sym))


class Reduction:
    """A similarity reduction of a partial differential equation.

    Attributes
    ==========

    z : Expr
        The invariant of the symmetry on the independent variables (the
        similarity variable), an expression in them.
    variable : Symbol
        The symbol standing for ``z`` in the reduced equation.
    F : applied undefined function
        The unknown ``F(z)`` of the reduced equation.
    solution : Expr
        The invariant solution ``u = phi(x, F(z))``, with ``F(z)``
        written in the independent variables.
    ode : Expr
        The reduced ordinary differential equation for ``F``, an
        expression equal to zero.
    """

    def __init__(self, z: Expr, variable: Symbol, F: AppliedUndef, solution: Expr, ode: Expr) -> None:
        self.z: Final[Expr] = z
        self.variable: Final[Symbol] = variable
        self.F: Final[AppliedUndef] = F
        self.solution: Final[Expr] = solution
        self.ode: Final[Expr] = ode

    def __repr__(self) -> str:
        return "Reduction(z=%s, solution=%s, ode=%s)" % (self.z, self.solution, self.ode)


# ---------------------------------------------------------------------------
# the steps which stay on SymPy

def _dsolve(equation: Basic, f: AppliedUndef, timeout: Optional[float]) -> Optional[list[Eq]]:
    """The solutions of an ODE by the native classical methods
    (:func:`~sympy_extras.solvers.dsolve.dsolve`) under the time limit
    (``None`` when it gives up)."""
    from .dsolve import dsolve
    return attempt(lambda: dsolve(equation, f), timeout, native=True)


def _solve(e: Expr, v: Symbol, timeout: Optional[float]) -> list[Expr]:
    """The solutions of ``e = 0`` for ``v``: natively when ``e`` is linear
    in ``v``, by the native port of SymPy's ``solve`` otherwise (none when it
    gives up)."""
    a = diff(e, v)
    if a != 0 and not a.has(v):
        b = e.subs(v, Integer(0))
        if isinstance(b, Expr) and not b.has(v):
            return [-b/a]
    from .solvers import solve_equation
    # (candidates without the conditions under which an explicit solution is the given branch of the
    # implicit one: every branch solves the equation)
    found = attempt(lambda: solve_equation(e, v, cases=False), timeout, native=True)
    return found if found is not None else []


def _constants(e: Basic) -> list[Symbol]:
    """The integration constants ``C1, C2, ...`` of a solution."""
    return sorted((c for c in e.free_symbols if is_constant_name(c.name)), key=lambda c: c.name)


# ---------------------------------------------------------------------------
# similarity reductions

def _invariant_of_flow(xi: Sequence[Expr], x: Sequence[Symbol],
                       timeout: Optional[float]) -> Optional[tuple[int, Expr]]:
    """An invariant `z(x)` of the vector field `\\sum \\xi^i \\partial_i` on
    the plane of two independent variables, and the index of the variable
    along which the characteristics are parametrized."""
    nonzero = [i for i, e in enumerate(xi) if e != 0]
    if not nonzero:
        return None
    if len(nonzero) == 1:
        i = nonzero[0]
        j = 1 - i
        return i, x[j]
    # prefer a constant xi as the parametrizing direction
    i = min(nonzero, key=lambda k: (not xi[k].is_number, str(xi[k])))
    j = 1 - i
    X = Function(free_name('X', names_in(list(xi) + list(x))))(x[i])
    sols = _dsolve(Eq(diff(X, x[i]), (xi[j]/xi[i]).subs(x[j], X)), X, timeout)
    if sols is None:
        return None
    for s in sols:
        constants = _constants(s)
        if len(constants) != 1:
            continue
        values = _solve(s.lhs - s.rhs, constants[0], timeout)
        if values:
            z = values[0].subs(X, x[j])
            assert isinstance(z, Expr)
            return i, simplify(z)
    return None


def similarity_reduction(pde: Equation, u: AppliedUndef, symmetry: Symmetry,
                         timeout: Optional[float] = DEFAULT_TIMEOUT) -> Reduction:
    """Reduce a partial differential equation in two independent
    variables to an ordinary differential equation with a point symmetry.

    The invariant solution has the form `u = \\phi(x, F(z))` where `z(x)` is
    an invariant of the symmetry on the independent variables and `F` a
    new unknown function; substituting it in the equation gives an
    ordinary differential equation for `F`. The infinitesimals of the
    independent variables must not depend on `u`.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.lie import JetSpace, Symmetry
    >>> from sympy_extras.solvers.pde import similarity_reduction
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> heat = u.diff(t) - u.diff(x, 2)
    >>> r = similarity_reduction(heat, u, Symmetry(JetSpace([u]), [0, 1], [0]))
    >>> r.z, r.solution, r.ode
    (x, F(x), Derivative(F(z), (z, 2)))
    """
    timeout = _limit(timeout)
    jets = JetSpace([u])
    if jets.q != 1:
        raise ValueError("one dependent variable is expected")
    if jets.p != 2:
        raise NotImplementedError("similarity reductions are implemented for two independent variables")
    x = jets.x
    usym = jets.u[0]
    xi = symmetry.xi
    eta = symmetry.eta[0]
    if any(e.has(usym) for e in xi):
        raise NotImplementedError("the infinitesimals of the independent variables depend on %s" % usym)
    if all(e == 0 for e in xi):
        raise NotImplementedError("the symmetry moves no independent variable: no similarity variable")
    found = _invariant_of_flow(xi, x, timeout)
    if found is None:
        raise NotImplementedError("no invariant of %s was found" % (symmetry,))
    i, z = found
    j = 1 - i
    # (names which the equation does not use: with a variable z the invariant
    # and the variable were one symbol)
    taken = names_in([_as_zero(pde), u, z, *xi, eta])
    zsym = Symbol(free_name('z', taken))
    F = Function(free_name('F', taken))
    Fz = F(zsym)
    # the invariant involving u: integrate du/dx_i = eta/xi^i along the characteristics
    Fzx = F(z)
    if eta == 0:
        phi: Expr = Fzx
    else:
        U = Function(free_name('U', taken))(x[i])
        if xi[i] == 0:
            raise NotImplementedError("the characteristic direction has a vanishing infinitesimal")
        # x_j on the characteristic z = const
        # the root which is x_j again when z is written in the variables (the
        # bug: the first root, -sqrt(x**2 + 8*z)/2 for z = t**2/2 - x**2/8, is
        # -sqrt(t**2), so that the invariant solution of u - u_t + 2*u_x = 0
        # with t*d/dx + x/4*d/dt + u*x/4*d/du held for t < 0 only)
        xj_found: Optional[Expr] = None
        for candidate in _solve(z - zsym, x[j], timeout):
            back = candidate.subs(zsym, z)
            assert isinstance(back, Expr)
            difference = attempt(lambda: simplify(back - x[j]), timeout, native=True)
            if difference is not None and difference == 0:
                xj_found = candidate
                break
        if xj_found is None:
            raise NotImplementedError("cannot solve the invariant %s for %s" % (z, x[j]))
        xj = xj_found
        rhs = (eta/xi[i]).subs({usym: U, x[j]: xj})
        sols = _dsolve(Eq(diff(U, x[i]), rhs), U, timeout)
        if sols is None:
            raise NotImplementedError("cannot integrate the characteristic equation for %s" % usym)
        phi_found: Optional[Expr] = None
        for s in sols:
            constants = _constants(s)
            if len(constants) != 1:
                continue
            expr = s.rhs.subs(constants[0], Fzx).subs(x[j], xj).subs(zsym, z)
            assert isinstance(expr, Expr)
            phi_found = expr
            break
        if phi_found is None:
            raise NotImplementedError("cannot integrate the characteristic equation for %s" % usym)
        phi = phi_found
    # substitute u = phi(x, F(z(x))) into the equation, with F_k the derivatives of F
    equation = jets.to_jet(_as_zero(pde))
    order = jets.order(equation)
    Fk = [Dummy('F_%d' % k) for k in range(order + 1)]
    ansatz = phi.subs(Fzx, Fk[0])
    dz = [diff(z, v) for v in x]

    def total(e: Expr, m: int) -> Expr:
        result = diff(e, x[m])
        for k in range(order):
            result = result + diff(e, Fk[k])*Fk[k + 1]*dz[m]
        return result

    values: dict[Basic, Basic] = {usym: ansatz}
    for a, J in jets.jets_in(equation):
        e = ansatz
        for m, count in enumerate(J):
            for _ in range(count):
                e = total(e, m)
        values[jets.jet(a, J)] = e
    reduced = _replaced(equation, values)
    # eliminate the independent variables in favour of z: the reduced
    # expression is an ordinary differential equation in F up to a factor
    ode = _eliminate(reduced, Fk, x, (j, i), z, zsym, timeout)
    if ode is None:
        raise NotImplementedError("the reduced equation still depends on the independent variables")
    # remove an overall factor (SymPy's factor_list in the derivatives of F,
    # the highest first)
    derivatives: dict[Basic, Basic] = {Fk[k]: Derivative(Fz, (zsym, k)) if k else Fz for k in range(order + 1)}
    try:
        _, factors = factor_list(ode, *[Fk[k] for k in range(order, 0, -1)], Fk[0])
        relevant = [f**m for f, m in factors if any(f.has(g) for g in Fk)]
        if len(relevant) == 1:
            ode = expand(relevant[0])
    except BasePolynomialError:
        pass
    ode = _replaced(ode, derivatives)
    return Reduction(z, zsym, Fz, phi, ode)


def _eliminate(reduced: Expr, Fk: Sequence[Symbol], x: Sequence[Symbol], order: Sequence[int],
               z: Expr, zsym: Symbol, timeout: Optional[float]) -> Optional[Expr]:
    """Substitute one independent variable by its value in terms of ``z``
    and the other, divide by the coefficient of the highest derivative and
    check that the other variable disappears."""
    terms = _polynomial_terms(reduced, Fk)
    if terms is None:
        return None
    if not terms:
        # every F(z) solves the equation (the invariant of a symmetry along
        # the characteristics of a first order equation): the reduced
        # equation is 0 (the bug: an IndexError, raised out of pdsolve_lie
        # for u_t + x*u_x = 0)
        return Integer(0)
    monomials = list(terms)
    for k in order:
        for value in _solve(z - zsym, x[k], timeout):
            coefficients: list[Expr] = []
            for c in terms.values():
                substituted = c.subs(x[k], value)
                assert isinstance(substituted, Expr)
                coefficients.append(substituted)
            leading = coefficients[0]
            if leading == 0:
                continue
            normalized: list[Expr] = []
            for c in coefficients:
                e = attempt(lambda: simplify(c/leading), timeout, native=True)
                # (an infinite quotient: the leading coefficient is zero on that
                # root, not written 0; the reduced equation of u - u_t + 2*u_x = 0
                # by t*d/dx + x/4*d/dt + u*x/4*d/du was F + zoo*F')
                if e is None or e.free_symbols & set(x) or e.has(ComplexInfinity, NaN, Infinity, NegativeInfinity):
                    normalized = []
                    break
                normalized.append(e)
            if normalized:
                result: list[Expr] = []
                for monomial, c in zip(monomials, normalized):
                    term = c
                    for f, n in zip(Fk, monomial):
                        term = term*f**n
                    result.append(term)
                return add(*result)
    return None


def check_pde_solution(pde: Equation, u: AppliedUndef, value: Expr, timeout: Optional[float] = DEFAULT_TIMEOUT
                       ) -> bool:
    """Whether ``u = value`` solves the partial differential equation:
    the derivatives are substituted and the result simplified to zero
    within the time limit (``False`` when it is not proven). The unknown
    at other arguments (``u(x, 0)``) is replaced by ``value`` there.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import exp
    >>> from sympy_extras.solvers.pde import check_pde_solution
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> heat = u.diff(t) - u.diff(x, 2)
    >>> check_pde_solution(heat, u, exp(-t)*exp(x)), check_pde_solution(heat, u, exp(-t)*exp(-x))
    (False, False)
    >>> check_pde_solution(heat, u, exp(t)*exp(x)), check_pde_solution(heat, u, x**2 + 2*t)
    (True, True)
    """
    timeout = _limit(timeout)
    equation = _as_zero(pde)
    replacements: dict[Basic, Basic] = {}
    # (sympy/sympy#32046 DD5) the unknown at other arguments, u(x, 0), is the solution there (the bug:
    # F(y - x)*exp(-x) - u(0, 0) was found to solve u_x + u_y + u + u(0, 0) = 0, u(0, 0) left a coefficient)
    for node in equation.atoms(AppliedUndef):
        if isinstance(node, AppliedUndef) and node.func == u.func and node != u and len(node.args) == len(u.args):
            replacements[node] = value._xreplace_evaluated(dict(zip(u.args, node.args)))
    for d in equation.atoms(Derivative):
        if isinstance(d, Derivative) and d.expr == u:
            replacements[d] = diff(value, *d.variables)
    replacements[u] = value
    substituted = _replaced(equation, replacements)
    if substituted == 0:
        return True
    # the partial derivatives of an undefined function at compound arguments in one form
    partials = UndefinedPartials()
    residual = attempt(lambda: simplify(partials.forward(substituted)), timeout, native=True)
    return residual is not None and residual == 0


def pdsolve_lie(pde: Equation, u: AppliedUndef, symmetries_: Optional[Sequence[Symmetry]] = None,
                degree: int = 2, check: bool = True, timeout: Optional[float] = DEFAULT_TIMEOUT) -> list[Eq]:
    """Group invariant solutions of a partial differential equation.

    Every point symmetry (those given, or the ones found with
    ``degree``) is used to reduce the equation to an ordinary differential
    equation for `F(z)` which SymPy's ``dsolve`` tries to solve; the
    solutions which :func:`check_pde_solution` verifies (when ``check`` is
    true) are returned as ``Eq(u(x, t), ...)``. A reduction to ``0 = 0``
    (every function of the invariant is a solution, as along the
    characteristics of a first order equation) gives the solution with an
    arbitrary function ``F`` of the invariant. Every step is abandoned
    after ``timeout`` seconds. An equation with the unknown at other
    arguments (``u(x, 0)``, ``u(y, x)``: a functional equation) gives
    ``[]``.

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.solvers.lie import JetSpace, Symmetry
    >>> from sympy_extras.solvers.pde import pdsolve_lie
    >>> x, t = symbols('x t')
    >>> u = Function('u')(x, t)
    >>> pdsolve_lie(u.diff(t) - u.diff(x, 2), u, [Symmetry(JetSpace([u]), [0, 1], [0])])
    [Eq(u(x, t), C1 + C2*x)]
    >>> pdsolve_lie(u.diff(t) + x*u.diff(x), u)
    [Eq(u(x, t), C1), Eq(u(x, t), F(x*exp(-t)))]
    """
    # (sympy/sympy#32046 DD5) the unknown at other arguments, u(x, 0), u(y, x): no equation the reductions take
    # (the bug: C1 + Integral(-u(x, 0), x) for u_x + u_y + u(x, 0) = 0, the unknown taken for a source)
    from .ode import at_other_arguments
    if at_other_arguments(pde, u):
        return []
    if symmetries_ is None:
        aside = Aside([pde, u])
        if aside.clashing:
            return aside.back(pdsolve_lie(aside.out(pde), aside.out(u), None, degree, check, timeout))
    timeout = _limit(timeout)
    syms = list(symmetries_) if symmetries_ is not None else pde_symmetries(pde, u, degree=degree)
    solutions: list[Eq] = []
    seen: set[Basic] = set()
    for sym in syms:
        try:
            reduction = similarity_reduction(pde, u, sym, timeout)
        except NotImplementedError:
            continue
        values: list[Expr] = []
        if reduction.ode == 0:
            # every F(z) gives a solution: the solution with the arbitrary function F
            values.append(reduction.solution)
        else:
            ode_solutions = _dsolve(reduction.ode, reduction.F, timeout)
            if ode_solutions is None:
                continue
            for s in ode_solutions:
                if s.lhs != reduction.F:
                    continue
                F_value = s.rhs.subs(reduction.variable, reduction.z)
                assert isinstance(F_value, Expr)
                value_found = reduction.solution.subs(reduction.F.function(reduction.z), F_value)
                assert isinstance(value_found, Expr)
                values.append(value_found)
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            if check and not check_pde_solution(pde, u, value, timeout):
                continue
            solutions.append(Eq(u, value))
    return solutions


def pdsolve(equation: Equation, u: AppliedUndef, ics: Optional[dict[Expr, Expr]] = None,
            timeout: Optional[float] = DEFAULT_TIMEOUT) -> list[Eq]:
    """The general solution of a partial differential equation, ``[]``
    when none of the methods applies (an equation solved by no method is
    not an equation without solutions).

    The methods, tried in this order:

    * a first order quasilinear equation: the method of characteristics
      (:func:`~sympy_extras.solvers.pde_first_order.pdsolve_first_order`),
      in any number of variables, with an arbitrary function ``F`` of the
      first integrals; with ``ics`` (``{u(x, 0): g(x)}``, data on a
      manifold of dimension `n - 1`), the solution of the Cauchy problem
      (:func:`~sympy_extras.solvers.pde_first_order.cauchy_problem`);
    * a nonlinear first order equation in two variables: a complete
      integral by Charpit's method, with the constants ``a``, ``b``
      (:func:`~sympy_extras.solvers.charpit.complete_integral`);
    * a linear equation with constant coefficients whose operator is a
      product of first order factors: the sum of their kernels plus a
      particular solution
      (:func:`~sympy_extras.solvers.pde_constant.pdsolve_constant`);
    * a linear second order equation in two variables whose canonical form
      is factorable (a Laplace invariant zero) or an ordinary differential
      equation (:func:`~sympy_extras.solvers.pde_second_order.pdsolve_second_order`).

    Every solution is verified by substitution. Initial conditions are
    taken for first order equations only (``NotImplementedError``
    otherwise).

    Examples
    ========

    >>> from sympy_extras.core import Function, symbols
    >>> from sympy_extras.functions import sin
    >>> from sympy_extras.solvers.pde import pdsolve
    >>> x, y, t, c = symbols('x y t c')
    >>> u = Function('u')(x, t)
    >>> pdsolve(u.diff(t) + c*u.diff(x), u)
    [Eq(u(x, t), F(-c*t + x))]
    >>> pdsolve(u.diff(t) + c*u.diff(x), u, ics={u.subs(t, 0): sin(x)})
    [Eq(u(x, t), -sin(c*t - x))]
    >>> pdsolve(u.diff(t, 2) - c**2*u.diff(x, 2), u)
    [Eq(u(x, t), F(c*t + x) + G(-c*t + x))]
    >>> v = Function('v')(x, y)
    >>> pdsolve(v.diff(x)*v.diff(y) - v, v)
    [Eq(v(x, y), (a*y + b + x)**2/(4*a))]
    """
    from .pde_common import JetEquation
    timeout = _limit(timeout)
    from .ode import at_other_arguments
    if at_other_arguments(equation, u):
        return []
    jet = JetEquation(equation, u)
    if jet.order == 1:
        from .pde_first_order import cauchy_problem, pdsolve_first_order, quasilinear_equation
        if quasilinear_equation(equation, u) is not None:
            if ics:
                return cauchy_problem(equation, u, ics, timeout)
            return pdsolve_first_order(equation, u, timeout)
        if ics:
            raise NotImplementedError("initial conditions of a nonlinear first order equation")
        if len(jet.variables) == 2:
            from .charpit import complete_integral
            found = attempt(lambda: complete_integral(equation, u), timeout, native=True)
            return [found] if found is not None else []
        return []
    if ics:
        raise NotImplementedError("initial conditions are taken for first order equations only")
    from .pde_constant import constant_coefficient_equation, pdsolve_constant
    if constant_coefficient_equation(equation, u) is not None:
        found_constant = pdsolve_constant(equation, u)
        if found_constant:
            return found_constant
    if jet.order == 2 and len(jet.variables) == 2:
        from .pde_second_order import pdsolve_second_order
        found_second = attempt(lambda: pdsolve_second_order(equation, u), timeout, native=True)
        if found_second:
            return found_second
    return []
