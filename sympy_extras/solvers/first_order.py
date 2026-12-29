"""First order ordinary differential equations of Abel, Chini and
d'Alembert–Lagrange type.

* **Chini's equation** `y' = f(x) y^n + g(x) y + h(x)`: the linear term
  is removed by `y = u e^{\\int g}`, giving `u' = F(x) u^n + H(x)`; with
  `s = (H/F)^{1/n}` and `u = s w` the equation becomes
  `w' = (H/s)(w^n + 1) - (s'/s) w`, which is separable exactly when
  `s'/H` is a constant `c` (Chini's invariant is constant):
  `\\int dw/(w^n + 1 - c w) = \\int H/s\\, dx + C`.
* **Abel's equation of the first kind** `y' = f_3 y^3 + f_2 y^2 + f_1 y
  + f_0` is Chini's equation with `n = 3` after the shift
  `y = v - f_2/(3 f_3)`; **Abel's equation of the second kind**
  `(y + g) y' = f_2 y^2 + f_1 y + f_0` becomes one of the first kind with
  `y + g = 1/w`. Only the constant-invariant cases are solved (the
  classical solvable classes; the general Abel equation has no closed
  form).
* **Riccati equations** `y' = a y^2 + b y + c` with rational
  coefficients are linearised, `y = -u'/(a u)`, and the second order
  linear equation is solved by Kovacic's algorithm or in special
  functions (:mod:`sympy_extras.solvers.linear_ode`), so Riccati
  equations without rational particular solutions (SymPy's requirement)
  get Bessel or hypergeometric general solutions.
* **d'Alembert–Lagrange equations** `y = x F(y') + G(y')`: with `p = y'`,
  differentiation gives the linear equation `dx/dp - x F'(p)/(p - F(p))
  = G'(p)/(p - F(p))` for `x(p)`, solved by ``dsolve``; the solution is
  parametric, `x = X(p, C)`, `y = X(p, C) F(p) + G(p)` (Clairaut's
  equation, `F(p) = p`, is solved by SymPy).

SymPy's ``dsolve`` has hints for Bernoulli, Riccati and Clairaut
equations but none for Abel, Chini or Lagrange equations.

The module works on the objects of the core and imports no SymPy: the
coefficients, the cancellations, the roots and the simplifications are
the native ones, the linearised Riccati equations are solved by the
native :mod:`~sympy_extras.solvers.linear_ode` and
:mod:`~sympy_extras.solvers.special`, and
:mod:`sympy_extras.solvers.first_order_sympy` is its face on SymPy
objects. The antiderivatives of Chini's separated equation come from the
native indefinite integration (:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`,
SymPy's routes its last methods), the linear equation of a Lagrange
equation is solved by the native classical hints of
:func:`~sympy_extras.solvers.dsolve.dsolve`, and the Prelle–Singer procedure of :mod:`sympy_extras.solvers.darboux` is native.

References
==========

.. [Kamke] E. Kamke, Differentialgleichungen: Lösungsmethoden und
   Lösungen, Band 1, §4.9 (Abel), §4.10 (Chini), §4.11 (d'Alembert).

Examples
========

>>> from sympy_extras.core import Function, Symbol
>>> from sympy_extras.solvers.first_order import riccati_ode
>>> x = Symbol('x')
>>> y = Function('y')(x)
>>> riccati_ode(y.diff(x) + y**2 - 2/x**2, y)
Eq(y(x), (2*C1*x**3 - 1)/(C1*x**4 + x))
"""
from __future__ import annotations

from typing import Callable, Final, Optional, Sequence

from sympy_extras.core.add import Add
from sympy_extras.core.basic import Basic, preorder_traversal
from sympy_extras.core.containers import Tuple
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, Derivative, Function, expand
from sympy_extras.core.numbers import Integer, Rational, nan, zoo
from sympy_extras.core.power import Pow
from sympy_extras.core.relational import Eq
from sympy_extras.core.symbol import Dummy, Symbol
from sympy_extras.functions.elementary.exponential import Exp, Log, exp, log
from sympy_extras.functions.elementary.miscellaneous import real_root
from sympy_extras.polys.polyerrors import BasePolynomialError
from sympy_extras.polys.polytools import cancel
from sympy_extras.simplify.powsimp import powdenest
from sympy_extras.simplify.simplify import simplify
from sympy_extras._timeout import attempt
from sympy_extras.settings import settings

from ._names import Aside
from ._special_values import solution_cases
from .kovacic import _coefficients
from .linear_ode import has_integral

__all__ = ['riccati_ode', 'chini_ode', 'abel_ode', 'lagrange_ode', 'dsolve_first_order', 'bernoulli_relation', 'riccati_by_substitution', 'clairaut_ode', 'dalembert_ode',
           'solvable_for_y_ode', 'solvable_for_x_ode', 'singular_solutions', 'higher_degree_ode',
           'first_order_solutions', 'completed_solutions']

_ZERO: Final[Expr] = Integer(0)
_ONE: Final[Expr] = Integer(1)

#: what the polynomial routines raise on coefficients they cannot take
_FAILURES = (BasePolynomialError, NotImplementedError, ValueError, TypeError, ZeroDivisionError)

#: a solver of first order equations: an (implicit) solution or ``None``
Solver = Callable[[Basic, AppliedUndef], Optional[Basic]]


def _replaced(e: Expr, rule: dict[Basic, Basic]) -> Expr:
    """``e`` with the keys of ``rule`` replaced, evaluated (SymPy's
    ``xreplace``)."""
    value = e._xreplace_evaluated(rule)
    if not isinstance(value, Expr):
        raise TypeError("%s is not an expression" % (value,))
    return value


def _normal(e: Expr) -> Expr:
    """The normal form ``p/q`` of a rational function (``e`` itself when
    the native ``cancel`` cannot take its coefficients)."""
    try:
        return cancel(e)
    except _FAILURES:
        return e


def _all_coeffs(e: Expr, v: Symbol, normal_form: bool = True) -> Optional[list[Expr]]:
    """The coefficients of ``e`` as a polynomial in ``v``, from the leading
    one down and each in its normal form (SymPy's ``Poly(e, v).all_coeffs()``,
    the coefficients any expressions free of ``v``), ``None`` when ``e`` is
    no polynomial in ``v``; ``[]`` for zero. Without ``normal_form`` the
    coefficients are the sums of the expanded terms (SymPy's domain
    ``EX``)."""
    try:
        terms = _coefficients(e, v)
    except ValueError:
        return None
    normal = {k: _normal(c) if normal_form else c for k, c in terms.items()}
    normal = {k: c for k, c in normal.items() if c != _ZERO}
    if not normal:
        return []
    return [normal.get(k, _ZERO) for k in range(max(normal), -1, -1)]


def _degree(coefficients: list[Expr]) -> int:
    """The degree of the polynomial of :func:`_all_coeffs` (``-1`` for
    zero)."""
    return len(coefficients) - 1


def _as_zero(equation: Basic) -> Expr:
    if isinstance(equation, Eq):
        return equation.lhs - equation.rhs
    if not isinstance(equation, Expr):
        raise TypeError("%s is not an equation" % (equation,))
    return equation


def _derivative_polynomial(equation: Basic, f: AppliedUndef) -> tuple[Expr, Symbol, Symbol, Symbol]:
    """``F(x, y, p) = 0`` with symbols for ``f`` and ``f'``."""
    x_ = f.args[0]
    if not isinstance(x_, Symbol):
        raise ValueError("the function must depend on a symbol")
    lhs = _as_zero(equation)
    u, p = Dummy('y'), Dummy('p')
    in_p = _replaced(lhs, {Derivative(f, x_): p})
    # the derivatives left are looked for before f is replaced: the
    # evaluating replacement makes Derivative(u, (x, 2)) zero
    if in_p.atoms(Derivative):
        raise ValueError("a first order equation in %s is expected" % (f,))
    replaced = _replaced(in_p, {f: u})
    if replaced.atoms(Derivative) or replaced.has(f):
        raise ValueError("a first order equation in %s is expected" % (f,))
    return replaced, x_, u, p


def _integrate(e: Expr, v: Symbol) -> Expr:
    """An antiderivative by the native verified indefinite integration
    (:func:`~sympy_extras.integrals.indefinite.closed_antiderivative`,
    SymPy's routes last), the unevaluated
    :class:`~sympy_extras.integrals.integral.Integral` when none is found."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    from sympy_extras.integrals.integral import Integral
    found = closed_antiderivative(e, v)
    return Integral(e, v) if found is None else found


def _explicit_rhs(F: Expr, p: Symbol) -> Optional[Expr]:
    """``p`` solved from ``F = 0`` when ``F`` is linear in ``p``."""
    coefficients = _all_coeffs(F, p)
    if coefficients is None or _degree(coefficients) != 1:
        return None
    a1, a0 = coefficients
    return _normal(-a0/a1)


def chini_ode(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    """An implicit solution of Chini's equation ``y' = f(x) y**n + g(x) y +
    h(x)`` (``n != 1`` a number) when its invariant is constant, else
    ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.first_order import chini_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> chini_ode(y.diff(x) - x**2*y**3 + x**2, y)      # doctest: +ELLIPSIS
    Eq(...)
    """
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.solve(lambda: chini_ode(aside.out(equation), aside.out(f)))
    F, x, u, p = _derivative_polynomial(equation, f)
    rhs = _explicit_rhs(F, p)
    if rhs is None:
        return None
    return _chini(rhs, x, u, f)


def _chini(rhs: Expr, x: Symbol, u: Symbol, f: Expr) -> Optional[Basic]:
    terms: dict[Expr, Expr] = {}
    for term in Add.make_args(expand(rhs)):
        coefficient, part = term.as_independent(u, as_Add=False)
        exponent: Expr
        if part == _ONE:
            exponent = _ZERO
        elif part == u:
            exponent = _ONE
        elif isinstance(part, Pow) and part.base == u and not part.exp.has(u, x):
            exponent = part.exp
        else:
            return None
        terms[exponent] = terms.get(exponent, _ZERO) + coefficient
    exponents = [e for e in terms if e != _ZERO and e != _ONE]
    if len(exponents) != 1:
        return None
    n = exponents[0]
    if not n.is_number or n == _ZERO:
        return None
    fn, g, h = terms[n], terms.get(_ONE, _ZERO), terms.get(_ZERO, _ZERO)
    if fn == _ZERO or h == _ZERO:
        return None
    # y = v exp(G), G = Integral(g): v' = fn exp((n-1)G) v**n + h exp(-G)
    G = _integrate(g, x) if g != _ZERO else _ZERO
    if has_integral(G):
        return None
    Fx = fn*exp((n - 1)*G)
    Hx = h*exp(-G)
    ratio = _normal(Hx/Fx)
    if n.is_integer and n.is_odd:
        # the real n-th root (the principal root of a negative number is complex)
        s = powdenest(real_root(ratio, n), force=True)
    else:
        s = powdenest(ratio**(1/n), force=True)
    c = simplify(powdenest(s.diff(x)/Hx, force=True))
    if c.has(x):
        return None
    w = Dummy('w')
    left = _integrate(1/(w**n + 1 - c*w), w)
    right = _integrate(_normal(Hx/s), x)
    C1 = Symbol('C1')
    w_value = f*exp(-G)/s
    return Eq(left.subs(w, w_value), right + C1)


def _abel_relation_holds(solution: Basic, coefficients: tuple[Expr, Expr, Expr, Expr], x: Symbol,
                         f: AppliedUndef) -> bool:
    """Whether an implicit relation returned for an Abel equation defines
    solutions of it (see :func:`sympy_extras.solvers.abel._defines_solution`)."""
    from .abel import _defines_solution
    if not isinstance(solution, Eq):
        return True
    relation = solution.lhs - solution.rhs
    return _defines_solution(relation, coefficients, x, f, Symbol('C1'))


def abel_ode(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    """An implicit solution of Abel's equations ``y' = f3 y**3 + f2 y**2 +
    f1 y + f0`` (first kind) and ``(y + g) y' = f2 y**2 + f1 y + f0``
    (second kind) in the constant-invariant cases, else ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.first_order import abel_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> abel_ode(y.diff(x) - y**3 - 3*y**2 - 3*y, y)     # doctest: +ELLIPSIS
    Eq(...)
    """
    from .abel import abel_by_invariants, constant_invariant, abel_coefficients
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.solve(lambda: abel_ode(aside.out(equation), aside.out(f)))
    F, x, u, p = _derivative_polynomial(equation, f)
    in_p = _all_coeffs(F, p)
    if in_p is None or _degree(in_p) != 1:
        return None
    a1, a0 = in_p
    # a1(x, y) y' + a0(x, y) = 0
    if not a1.has(u):
        rhs = _normal(-a0/a1)
        try:
            coefficients, _ = abel_coefficients(Eq(f.diff(x), _replaced(rhs, {u: f})), f)
        except ValueError:
            return None
        if constant_invariant(coefficients, x) is not False:
            solution = _abel_first_kind(rhs, x, u, f, f)
            # the relation can lose x altogether and imply y' = 0
            # (sympy-extras#38): it is checked against the equation first
            if solution is not None and _abel_relation_holds(solution, coefficients, x, f):
                return solution
        # a non-constant invariant: the integrable classes recognised
        # through the invariants (the AIR class and the representatives)
        return abel_by_invariants(equation, f)
    # second kind: a1 linear in y, a0 quadratic in y
    p1 = _all_coeffs(a1, u)
    p0 = _all_coeffs(-a0, u)
    if p1 is None or p0 is None or _degree(p1) != 1 or _degree(p0) > 2:
        return None
    lead = p1[0]
    g = _normal(p1[1]/lead)
    rhs = _normal(-a0/lead)
    # y + g = 1/w: w' = -(y + g)' w**2 = -(rhs/(y + g) - g') w**2
    w = Dummy('w')
    v = 1/w - g
    w_rhs = _normal(-(_replaced(rhs, {u: v})*w - g.diff(x))*w**2)
    W = Function('W')(x)
    try:
        coefficients, _ = abel_coefficients(Eq(W.diff(x), _replaced(w_rhs, {w: W})), W)
    except ValueError:
        return None
    if constant_invariant(coefficients, x) is not False:
        solution = _abel_first_kind(w_rhs, x, w, 1/(f + g), f)
        # checked on the equation for W = 1/(y + g) (sympy-extras#38: the
        # relation of y y' = y + x had lost y and x altogether)
        if solution is not None and _abel_relation_holds(solution._xreplace_evaluated({f: 1/W - g}),
                                                         coefficients, x, W):
            return solution
    first_kind = abel_by_invariants(Eq(W.diff(x), _replaced(w_rhs, {w: W})), W)
    if not isinstance(first_kind, Eq):
        return None
    back: dict[Basic, Basic] = {W: 1/(f + g)}
    return Eq(first_kind.lhs.subs(back), first_kind.rhs.subs(back))


def _abel_first_kind(rhs: Expr, x: Symbol, u: Symbol, value: Expr, f: AppliedUndef) -> Optional[Basic]:
    """``u' = rhs(x, u)`` cubic in ``u``, with ``u`` standing for ``value``
    (an expression in ``f``)."""
    coefficients = _all_coeffs(expand(rhs), u)
    if coefficients is None or _degree(coefficients) != 3:
        return None
    f3, f2, f1, f0 = coefficients
    if f2 == _ZERO:
        return _chini_for(rhs, x, u, value)
    shift = _normal(f2/(3*f3))
    v = Dummy('v')
    # u = v - shift: v' = rhs(x, v - shift) + shift'
    new_rhs = expand(_replaced(rhs, {u: v - shift}) + shift.diff(x))
    return _chini_for(new_rhs, x, v, value + shift)


def _chini_for(rhs: Expr, x: Symbol, u: Symbol, value: Expr) -> Optional[Basic]:
    placeholder = Function('Y')(x)
    solution = _chini(rhs, x, u, placeholder)
    if solution is None:
        return None
    return solution._xreplace_evaluated({placeholder: value})


def lagrange_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Basic]]:
    """The parametric solution ``[Eq(x, X(p)), Eq(y, Y(p))]`` of a
    d'Alembert–Lagrange equation ``y = x F(y') + G(y')`` (``p = y'`` the
    parameter), or ``None``.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.solvers.first_order import lagrange_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> lagrange_ode(Eq(y, 2*x*y.diff(x) + y.diff(x)**2), y)
    [Eq(x, C1/p**2 - 2*p/3), Eq(y(x), (6*C1 - p**3)/(3*p))]
    """
    # (the parameter of the solution is named p: with a coefficient p the two
    # were one symbol, and the solution Eq(x, C1/p**2 - 3*p**2/4) was wrong)
    aside = Aside([equation, f], ('p',))
    if aside.clashing:
        solved_apart = lagrange_ode(aside.out(equation), aside.out(f))
        return None if solved_apart is None else aside.back(solved_apart)
    F, x, u, p = _derivative_polynomial(equation, f)
    in_u = _all_coeffs(F, u)
    if in_u is None or _degree(in_u) != 1:
        return None
    a1, a0 = in_u
    rhs = _normal(-a0/a1)   # y = rhs(x, p)
    in_x = _all_coeffs(rhs, x)
    if in_x is None or _degree(in_x) != 1:
        return None
    Fp, Gp = in_x
    if Fp.has(x) or Gp.has(x):
        return None
    if _normal(Fp - p) == _ZERO:
        return None   # Clairaut: SymPy's hint
    parameter = Symbol('p')
    Fp, Gp = _replaced(Fp, {p: parameter}), _replaced(Gp, {p: parameter})
    from .dsolve import dsolve
    X = Function('X')(parameter)
    linear = Eq(X.diff(parameter) - X*Fp.diff(parameter)/(parameter - Fp), Gp.diff(parameter)/(parameter - Fp))
    found = attempt(lambda: dsolve(linear, X), settings.timeout, native=True)
    solved = found[0] if found is not None and len(found) == 1 else None
    if solved is None or solved.lhs != X:
        return None
    X_value = solved.rhs
    if has_integral(X_value):
        return None
    return [Eq(x, X_value), Eq(f, simplify(X_value*Fp + Gp))]


def riccati_ode(equation: Basic, f: AppliedUndef, special_values: bool = True) -> Optional[Basic]:
    """The general solution of a Riccati equation ``y' = a(x) y**2 + b(x) y
    + c(x)`` with rational coefficients through the linear equation
    ``u'' - (a'/a + b) u' + a c u = 0`` (``y = -u'/(a u)``), solved by
    :func:`~sympy_extras.solvers.linear_ode.dsolve_linear` (Kovacic's
    algorithm and the special functions): ``y = -(u1' + C1 u2')/(a (u1 +
    C1 u2))``. ``None`` when the linear equation is not solved. SymPy's
    Riccati hints need a rational particular solution.

    With ``special_values``, the solution of an equation with parameters
    gets cases for the isolated values of the parameters at which it is
    undefined or loses its constant (``u1, u2`` dependent there), the
    equation solved again at each
    (:mod:`sympy_extras.solvers._special_values`).

    When the linear equation has a single hyperexponential solution ``u1``,
    the second is ``u1`` times an integral; when Risch's algorithm proves
    that integral not elementary, its antiderivative is looked for during a
    tenth of the time limit only, and kept unevaluated otherwise (see
    ``docs/conventions.md``).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.solvers.first_order import riccati_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> riccati_ode(y.diff(x) + y**2 - 2/x**2, y)
    Eq(y(x), (2*C1*x**3 - 1)/(C1*x**4 + x))
    """
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.solve(lambda: riccati_ode(aside.out(equation), aside.out(f), special_values))
    found = _riccati(equation, f)
    if special_values and found is not None:
        cased = solution_cases([found], equation, f, lambda at: _solutions_at(at, f, riccati_ode))
        if cased is not None:
            return cased[0]
    return found


def _solutions_of(solution: Optional[Basic]) -> list[Basic]:
    return [] if solution is None else [solution]


def _explicit(solutions: list[Basic], f: AppliedUndef) -> bool:
    return bool(solutions) and all(isinstance(s, Eq) and s.lhs == f and not s.rhs.has(f) for s in solutions)


def _solutions_at(at: Basic, f: AppliedUndef, solver: Solver) -> list[Basic]:
    """The solutions of the equation ``at`` (an equation with a point of
    its parameters substituted) by ``solver``, and when they are not
    explicit, or not found, by the classical hints of the native
    :func:`~sympy_extras.solvers.dsolve.dsolve` (separable, Bernoulli,
    linear, exact and homogeneous equations), then by the other first order
    solvers: ``y' = x*y**2 - 2*y + 1/(x + 1)`` (the point ``k = -3`` of
    ``y' = x*y**2 + (k + 1)*y - (k + 2)/(x + 1)``) or the linear ``y' = x
    - y`` (whose Prelle-Singer solution is implicit). The explicit
    solutions first; the implicit ones are inverted by the caller."""
    from .dsolve import dsolve
    found = _solutions_of(attempt(lambda: solver(at, f), settings.timeout, native=True))
    if _explicit(found, f):
        return found
    classical = attempt(lambda: dsolve(at, f), settings.timeout, native=True)
    others: list[Basic] = [s for s in classical] if classical else []
    if _explicit(others, f):
        return others
    if solver is not dsolve_first_order:
        first = _solutions_of(attempt(lambda: dsolve_first_order(at, f), settings.timeout, native=True))
        if _explicit(first, f):
            return first
        if not found:
            found = first
    return found or others


def _riccati(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    from .linear_ode import dsolve_linear
    from .special import special_solutions
    F, x, u, p = _derivative_polynomial(equation, f)
    rhs = _explicit_rhs(F, p)
    if rhs is None:
        return None
    coefficients = _all_coeffs(expand(rhs), u)
    if coefficients is None or _degree(coefficients) != 2:
        return None
    a, b, c = coefficients
    if not all(coefficient.is_rational_function(x) for coefficient in (a, b, c)):
        return None
    w = Function('u')(x)
    linear = w.diff(x, 2) - (a.diff(x)/a + b)*w.diff(x) + a*c*w
    # the special functions are recognised at once; Kovacic's algorithm
    # (inside dsolve_linear) is slow to fail on equations without
    # Liouvillian solutions
    solutions = attempt(lambda: special_solutions(linear, w), settings.timeout, native=True)
    if not solutions:
        # a single hyperexponential solution, found by an exhaustive search: the second solution is not
        # hyperexponential, it is u1 times an integral (Kovacic's first case), kept unevaluated when it has
        # no closed form. dsolve_linear tried that integral twice up to the time limit and gave up:
        # y' = y + 2*y**2 + c(x), with the rational solution -2*x - 2 - 1/(x - 2), gave no solution after
        # 274 s (sympy/sympy#32046 DR9)
        single = attempt(lambda: _single_hyperexponential(linear, w), settings.timeout, native=True)
        if single is not None:
            unevaluated = _riccati_with_integral(single, a, b, x)
            if unevaluated is not None:
                return Eq(f, unevaluated)
    if not solutions or len(solutions) < 2:
        # one special solution only: the basis of dsolve_linear when it has two (at k = -3, y' = x*y**2
        # - 2*y + 1/(x + 1) has u'' - (1/x - 2)*u' + x*u/(x + 1) = 0, whose only special solution is a
        # hyper((2,), (), x + 1) which reduction of order does not integrate, while dsolve_linear finds
        # (x + 1)*exp(-x) and (x + 1)*(log(x + 1) + 1/(x + 1))*exp(-x))
        basis = attempt(lambda: dsolve_linear(linear, w, special_values=False), settings.timeout, native=True)
        if basis and (not solutions or len(basis) >= 2):
            solutions = basis
    if not solutions:
        return None
    C1 = Symbol('C1')
    u1 = solutions[0]
    if len(solutions) >= 2:
        u2 = solutions[1]
    else:
        # a particular solution only: the second by reduction of order,
        # u2 = u1*Integral(W/u1**2) with the Wronskian W = a*exp(Integral(b))
        # (the particular y = -u1'/(a u1) alone, without a constant, was
        # returned as the general solution: y = 0 for y' = y**2/x - x*y)
        u2_found = _second_solution(u1, a, b, x)
        if u2_found is None:
            return None
        u2 = u2_found
    numerator = u1.diff(x) + C1*u2.diff(x)
    denominator = a*(u1 + C1*u2)
    value = -numerator/denominator
    if value.is_rational_function(x):
        value = _normal(value)
    return Eq(f, value)


def _kernels(coefficients: Sequence[Expr], x: Symbol) -> list[tuple[Expr, Expr]]:
    """The candidates ``(g(x), h(t))`` of a new variable ``t = g(x)``, with
    ``x = h(t)``, for coefficients rational in ``g``: the exponentials
    ``exp(k*x)``, the sine, cosine and tangent of ``x``, ``log(x)`` and the
    roots ``x**(1/q)`` found in the coefficients (``h`` in a placeholder
    ``t``, :data:`_T`, real)."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Tan, acos, asin, atan
    found: list[tuple[Expr, Expr]] = []

    def add(g: Expr, h: Expr) -> None:
        if all(g != known for known, _ in found):
            found.append((g, h))

    nodes = [node for e in coefficients for node in preorder_traversal(e)]
    for node in nodes:
        if not isinstance(node, Expr) or not node.has(x):
            continue
        if isinstance(node, Exp):
            argument = node.args[0]
            if isinstance(argument, Expr):
                slope = _normal(argument.diff(x))
                if slope != _ZERO and not slope.has(x) and slope.is_number:
                    add(exp(x), log(_T))
        elif isinstance(node, (Sin, Cos, Tan)) and node.args[0] == x:
            inverse = asin(_T) if isinstance(node, Sin) else acos(_T) if isinstance(node, Cos) else atan(_T)
            add(node, inverse)
        elif isinstance(node, Log) and node.args[0] == x:
            add(node, exp(_T))
        elif isinstance(node, Pow) and node.base == x and isinstance(node.exp, Rational) and \
                not node.exp.is_integer:
            q = Integer(node.exp.q)
            add(x**(1/q), _T**q)
    return found


#: the placeholder of the new variable of :func:`_kernels`
_T: Final[Symbol] = Dummy('t', real=True)


def riccati_by_substitution(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    """The general solution of a Riccati equation ``y' = a y**2 + b y + c``
    whose coefficients are not rational in ``x`` but become rational in a
    new variable ``t = g(x)`` (``exp(x)``, ``sin(x)``, ``cos(x)``,
    ``tan(x)``, ``log(x)``, ``x**(1/q)``): ``dy/dt = (a y**2 + b y +
    c)/g'(x)`` with rational coefficients in ``t`` is solved by
    :func:`riccati_ode`; ``None`` otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.solvers.first_order import riccati_by_substitution
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> riccati_by_substitution(y.diff(x) + y**2*sin(x) - 2*sin(x)/cos(x)**2, y)
    Eq(y(x), (-2*C1*cos(x)**3 + 1)/(C1*cos(x)**4 + cos(x)))
    """
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.solve(lambda: riccati_by_substitution(aside.out(equation), aside.out(f)))
    F, x, u, p = _derivative_polynomial(equation, f)
    rhs = _explicit_rhs(F, p)
    if rhs is None:
        return None
    coefficients = _all_coeffs(expand(rhs), u)
    if coefficients is None or _degree(coefficients) != 2:
        return None
    a, b, c = coefficients
    if all(coefficient.is_rational_function(x) for coefficient in (a, b, c)):
        return None
    return _riccati_transformed(a, b, c, x, f)


def _riccati_transformed(a: Expr, b: Expr, c: Expr, x: Symbol, f: AppliedUndef) -> Optional[Basic]:
    """The general solution of ``y' = a y**2 + b y + c`` whose coefficients
    divided by ``g'(x)`` are rational functions of ``t = g(x)`` (one of
    :func:`_kernels`): ``dy/dt = A y**2 + B y + C`` has rational
    coefficients and is solved by :func:`_riccati`, its solution written
    back in ``x`` (``y' + y**2*sin(x) = 2*sin(x)/cos(x)**2`` is ``dy/dt =
    y**2 - 2/t**2`` in ``t = cos(x)``). ``None`` when no kernel makes them
    rational or the equation in ``t`` is not solved."""
    from ._names import free_name, names_in
    taken = names_in([a, b, c, f])
    t = Symbol(free_name('t', taken), real=True)
    Y = Function(free_name('Y', taken))(t)
    for g, h in _kernels([a, b, c], x):
        inverse = _replaced(h, {_T: t})
        slope = g.diff(x)
        transformed: list[Expr] = []
        for coefficient in (a, b, c):
            value = _without_compositions(_replaced(coefficient/slope, {x: inverse}))
            value = _normal(_tidy(value))
            if value.has(x) or not value.is_rational_function(t):
                break
            transformed.append(value)
        if len(transformed) != 3:
            continue
        A, B, C = transformed
        found = attempt(lambda: _riccati(Eq(Y.diff(t), A*Y**2 + B*Y + C), Y), settings.timeout, native=True)
        if not isinstance(found, Eq) or found.lhs != Y or not isinstance(found.rhs, Expr):
            continue
        value = _replaced(found.rhs, {t: g})
        if isinstance(g, Exp):
            # log(exp(x)) is x for the real x of the equation (the solution is checked by the callers)
            value = _replaced(value, {log(g): x})
        return Eq(f, _tidy(value))
    return None


def _second_solution(u1: Expr, a: Expr, b: Expr, x: Symbol) -> Optional[Expr]:
    """A second solution of ``u'' - (a'/a + b) u' + a c u = 0`` from the
    solution ``u1`` by reduction of order, ``u1*Integral(W/u1**2)`` with
    the Wronskian ``W = a*exp(Integral(b))``; ``None`` when an integral has
    no closed form."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    B = closed_antiderivative(b, x) if b != _ZERO else _ZERO
    if B is None:
        return None
    w = _normal(a*exp(B)/u1**2)
    V = closed_antiderivative(w, x)
    if V is None or V == _ZERO:
        return None
    return u1*V


def _single_hyperexponential(linear: Expr, w: AppliedUndef) -> Optional[Expr]:
    """The hyperexponential solution of the second order linear equation
    ``linear`` in ``w`` when it has exactly one up to constant factors,
    found by an exhaustive search
    (:func:`~sympy_extras.solvers.linear_ode.hyperexponential_search`);
    ``None`` otherwise (none, two, or a search which may have missed
    one)."""
    from .linear_ode import LinearOperator, hyperexponential_search
    found, complete = hyperexponential_search(LinearOperator.from_equation(linear, w))
    if len(found) != 1 or not complete:
        return None
    return found[0]


def _rational_and_exponent(u: Expr, x: Symbol) -> Optional[tuple[Expr, Expr]]:
    """``(R, E)`` with ``u = R*exp(E)`` for a hyperexponential ``u`` written
    as a product of a rational function and exponentials; ``None`` for
    another form."""
    from sympy_extras.core.add import add
    from sympy_extras.core.mul import Mul, mul
    rational: list[Expr] = []
    exponents: list[Expr] = []
    for factor in (u.args if isinstance(u, Mul) else (u,)):
        assert isinstance(factor, Expr)
        if isinstance(factor, Exp):
            exponents.append(factor.exp)
        elif isinstance(factor, Pow) and isinstance(factor.base, Exp) and isinstance(factor.exp, Integer):
            exponents.append(factor.exp*factor.base.exp)
        elif factor.is_rational_function(x):
            rational.append(factor)
        else:
            return None
    return _normal(mul(*rational)), expand(add(*exponents))


def _proved_nonelementary(f: Expr, x: Symbol) -> bool:
    """Whether Risch's algorithm proves that ``f`` has no elementary
    antiderivative (a ``NonElementaryIntegral`` in its answer), within a
    tenth of the time limit."""
    from sympy_extras.integrals.risch.risch import NonElementaryIntegral, risch_integrate
    found = attempt(lambda: risch_integrate(f, x), None if settings.timeout is None else settings.timeout/10,
                    native=True)
    return found is not None and found.has(NonElementaryIntegral)


def _riccati_with_integral(u1: Expr, a: Expr, b: Expr, x: Symbol) -> Optional[Expr]:
    """The general solution ``y1 - C1*w/(a*(1 + C1*V))`` of the Riccati
    equation whose linear equation has the single hyperexponential solution
    ``u1`` (:func:`_riccati`): ``y1 = -u1'/(a*u1)`` is its rational solution,
    ``w = W/u1**2`` with the Wronskian ``W = a*exp(Integral(b))``, and
    ``V = Integral(w)``, the second solution ``u1*V`` of the linear equation
    by reduction of order. Only when ``V`` has no closed form, kept
    unevaluated (with a closed form the basis of :func:`_riccati` writes the
    solution); ``None`` otherwise."""
    from sympy_extras.integrals.indefinite import closed_antiderivative
    from sympy_extras.integrals.integral import Integral
    from sympy_extras.polys.polytools import factor
    parts = _rational_and_exponent(u1, x)
    B = closed_antiderivative(b, x) if b != _ZERO else _ZERO
    if parts is None or B is None:
        return None
    R, E = parts
    y1 = _normal(-(R.diff(x) + R*E.diff(x))/(a*R))
    w = a*exp(expand(B - 2*E))/factor(R)**2
    # (a short attempt, a tenth of the time limit, at an integral which Risch's algorithm proves not elementary:
    # only a special function writes it, which the methods which are not heuristic find at once. The heuristic
    # search ran to the time limit twice, 65 s for sympy/sympy#32046 DR9 under a limit of 10 s, whose integral
    # has no closed form)
    seconds = settings.timeout/10 if settings.timeout is not None and _proved_nonelementary(w, x) else None
    if closed_antiderivative(w, x, seconds=seconds) is not None:
        return None
    C1 = Symbol('C1')
    return y1 - C1*w/(a*(1 + C1*Integral(w, x)))


def bernoulli_relation(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    """The implicit solution ``y**(1 - n) = v`` of Bernoulli's equation
    ``y' = P(x) y + Q(x) y**n`` with ``n`` a rational number which is no
    integer, ``v = (Integral((1 - n) Q mu) + C1)/mu`` the solution of the
    linear ``v' = (1 - n)(P v + Q)``, ``mu = exp(-(1 - n) Integral(P))``;
    ``None`` for another equation or when the integrals have no closed
    form. The explicit ``y = v**(1/(1 - n))`` solves the equation only
    where ``v`` is on the branch of the root (``v >= 0`` for ``n = 1/2``):
    the relation says so.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, sqrt
    >>> from sympy_extras.solvers.first_order import bernoulli_relation
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> bernoulli_relation(y.diff(x) + y - x*sqrt(y), y)
    Eq(sqrt(y(x)), C1*exp(-x/2) + x - 2)
    """
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.solve(lambda: bernoulli_relation(aside.out(equation), aside.out(f)))
    F, x, u, p = _derivative_polynomial(equation, f)
    rhs = _explicit_rhs(F, p)
    if rhs is None:
        return None
    P: Expr = _ZERO
    Q: Expr = _ZERO
    n: Optional[Expr] = None
    for term in Add.make_args(expand(rhs)):
        coefficient, part = term.as_independent(u, as_Add=False)
        if part == u:
            P = P + coefficient
        elif isinstance(part, Pow) and part.base == u and isinstance(part.exp, Rational) and \
                not part.exp.is_integer and (n is None or n == part.exp):
            n = part.exp
            Q = Q + coefficient
        else:
            return None
    if n is None or Q == _ZERO:
        return None
    k = 1 - n
    integrating = _integrate(_normal(-k*P), x) if P != _ZERO else _ZERO
    if has_integral(integrating):
        return None
    mu = powdenest(exp(integrating), force=True)
    quadrature = _integrate(_normal(k*Q*mu), x)
    if has_integral(quadrature):
        return None
    C1 = Symbol('C1')
    return Eq(f**k, _tidy(expand((quadrature + C1)/mu)))


def _prelle_singer(equation: Basic, f: AppliedUndef) -> Optional[Basic]:
    from .darboux import prelle_singer
    return prelle_singer(equation, f)


def dsolve_first_order(equation: Basic, f: AppliedUndef, special_values: bool = True) -> Optional[Basic]:
    """The Riccati general solution, the Chini/Abel implicit solution,
    the implicit solution of an equation ``y' = P(x, y)/Q(x, y)`` with
    polynomial ``P``, ``Q`` from the first integral of the Prelle–Singer
    procedure (:func:`~sympy_extras.solvers.darboux.prelle_singer`)
    or the Lagrange parametric solution (as a ``Tuple``) of a first order
    equation, else ``None``. With ``special_values``, an explicit
    solution of an equation with parameters gets cases for the isolated
    values of the parameters at which it is undefined or loses its
    constant, an implicit one ``Eq(F, G)`` becomes ``Eq(F - G with cases,
    0)`` for the values at which it is undefined
    (:mod:`sympy_extras.solvers._special_values`).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.solvers.first_order import dsolve_first_order
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> dsolve_first_order(Eq(y, 2*x*y.diff(x) + y.diff(x)**2), y)
    (Eq(x, C1/p**2 - 2*p/3), Eq(y(x), (6*C1 - p**3)/(3*p)))
    """
    aside = Aside([equation, f], ('p',))
    if aside.clashing:
        return aside.solve(lambda: dsolve_first_order(aside.out(equation), aside.out(f), special_values))
    methods: tuple[Solver, ...] = (bernoulli_relation, _riccati, abel_ode, chini_ode, riccati_by_substitution,
                                   _prelle_singer)
    for method in methods:
        solution = attempt(lambda: method(equation, f), settings.timeout, native=True)
        if solution is not None:
            if special_values and isinstance(solution, Eq):
                cased = solution_cases([solution], equation, f,
                                       lambda at: _solutions_at(at, f, dsolve_first_order))
                if cased is not None:
                    return cased[0]
            return solution
    parametric = attempt(lambda: lagrange_ode(equation, f), settings.timeout, native=True)
    if parametric:
        return Tuple(*parametric)
    return None


# ---------------------------------------------------------------------------
# equations which are not solved for y': Clairaut, d'Alembert-Lagrange,
# solvable for y or for x, and their singular solutions

def _solve(e: Expr, v: Symbol, seconds: Optional[float] = None) -> list[Expr]:
    """The solutions of ``e = 0`` for ``v`` by the native port of SymPy's
    ``solve`` (every branch it knows, without conditions), ``[]`` when it
    gives up within the time limit."""
    from .solvers import solve_equation
    limit = settings.timeout if seconds is None else seconds
    found = attempt(lambda: solve_equation(e, v, cases=False), limit, native=True)
    return [] if not found else [s for s in found if not s.has(v) and not s.has(nan, zoo)]


def _linear_solution(F: Expr, v: Symbol) -> Optional[Expr]:
    """``v`` from ``F = 0`` when ``F`` is a polynomial of degree one in
    ``v`` (its coefficients any expressions free of ``v``)."""
    coefficients = _all_coeffs(F, v)
    if coefficients is None or _degree(coefficients) != 1:
        return None
    a1, a0 = coefficients
    return _normal(-a0/a1)


def _not_solved_for_derivative(F: Expr, p: Symbol) -> bool:
    """Whether ``F(x, y, p) = 0`` is not an equation of degree one in
    ``p = y'`` (degree two or more, or ``p`` under a function)."""
    return F.has(p) and _explicit_rhs(F, p) is None


def _composition(outer: Basic, inner: Expr) -> Optional[Expr]:
    """``sin``, ``cos`` or ``tan`` of ``asin``, ``acos`` or ``atan`` of
    ``z`` written without them (SymPy's rules, identities of the principal
    branches which the core does not apply yet)."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.elementary.trigonometric import Acos, Asin, Atan, Cos, Sin, Tan
    if not isinstance(inner, (Asin, Acos, Atan)):
        return None
    z = inner.args[0]
    if not isinstance(z, Expr):
        return None
    table: dict[tuple[type, type], Expr] = {
        (Sin, Asin): z, (Cos, Asin): sqrt(1 - z**2), (Tan, Asin): z/sqrt(1 - z**2),
        (Sin, Acos): sqrt(1 - z**2), (Cos, Acos): z, (Tan, Acos): sqrt(1 - z**2)/z,
        (Sin, Atan): z/sqrt(1 + z**2), (Cos, Atan): 1/sqrt(1 + z**2), (Tan, Atan): z}
    for (outer_class, inner_class), value in table.items():
        if isinstance(outer, outer_class) and isinstance(inner, inner_class):
            return value
    return None


def _without_compositions(e: Expr) -> Expr:
    """``e`` with the trigonometric functions of inverse trigonometric
    functions written out (:func:`_composition`)."""
    from sympy_extras.functions.elementary.trigonometric import Cos, Sin, Tan
    rule: dict[Basic, Basic] = {}
    for node in preorder_traversal(e):
        if isinstance(node, (Sin, Cos, Tan)) and node not in rule:
            argument = node.args[0]
            value = _composition(node, argument) if isinstance(argument, Expr) else None
            if value is not None:
                rule[node] = value
    return _replaced(e, rule) if rule else e


def _tidy(e: Expr) -> Expr:
    """``e`` simplified within a tenth of the time limit (``e`` itself
    when that runs out), the trigonometric functions of inverse ones
    written out first."""
    e = _without_compositions(e)
    limit = None if settings.timeout is None else settings.timeout/10
    found = attempt(lambda: simplify(e), limit, native=True)
    return e if found is None else found


#: the points of the variable at which two forms of a solution are compared
_COMPARISON_POINTS: Final[tuple[Expr, ...]] = (Rational(3, 10), Rational(7, 10), Rational(13, 10), Rational(21, 10),
                                             Rational(-2, 5), Rational(-17, 10))


def _real_values(e: Expr, x: Symbol) -> list[Optional[complex]]:
    """The values of ``e`` at the comparison points (the other symbols at
    fixed positive values), ``None`` where it is not real and reliable."""
    from sympy_extras._numeric import reliable_complex
    others = sorted((s for s in e.free_symbols if isinstance(s, Symbol) and s != x), key=lambda s: s.name)
    values: list[Optional[complex]] = []
    for k, point in enumerate(_COMPARISON_POINTS):
        assignment: dict[Symbol, Expr] = {s: Rational(5 + 2*j + k, 4) for j, s in enumerate(others)}
        assignment[x] = point
        try:
            z = reliable_complex(e, 20, assignment)
        except (ArithmeticError, RecursionError) + _FAILURES:
            z = None
        values.append(z if z is not None and abs(z.imag) <= 1e-12*(1 + abs(z.real)) else None)
    return values


def _same_real_function(a: Expr, b: Expr, x: Symbol) -> bool:
    """Whether ``a`` and ``b`` agree at the comparison points where both
    are real (two of them at least), and are real at the same ones: two
    forms of one real solution (``2*sqrt(x)`` and ``2/sqrt(1/x)``)."""
    if a == b:
        return True
    va, vb = _real_values(a, x), _real_values(b, x)
    common = 0
    for za, zb in zip(va, vb):
        if (za is None) != (zb is None):
            return False
        if za is None or zb is None:
            continue
        if abs(za - zb) > 1e-10*(1 + abs(za)):
            return False
        common += 1
    return common >= 2


def _shorter_real_form(e: Expr, x: Symbol) -> Expr:
    """``e`` or a shorter form of it with the same real values: ``+-sqrt``
    of its square simplified (``sqrt(1 - x**2)`` for ``sqrt(-1/(x**2 -
    1))*(1 - x**2)``), the denominators rationalised."""
    from sympy_extras.core.power import sqrt
    from sympy_extras.simplify.radsimp import radsimp
    candidates: list[Expr] = []
    if any(isinstance(node, Pow) and not node.exp.is_integer for node in preorder_traversal(e)):
        square = _tidy(e**2)
        candidates += [sqrt(square), -sqrt(square)]
        try:
            candidates.append(_tidy(radsimp(e)))
        except _FAILURES:
            pass
    best = e
    for candidate in candidates:
        if candidate.has(nan, zoo) or _ops(candidate) >= _ops(best):
            continue
        if _same_real_function(candidate, e, x):
            best = candidate
    return best


def _ops(e: Expr) -> int:
    from sympy_extras.core.function import count_ops
    ops = count_ops(e)
    return int(ops) if isinstance(ops, Integer) else 0


def _tidy_relation(relation: Expr, x: Symbol, y: Basic) -> Expr:
    """The side of an implicit solution ``relation = C1`` in ``x`` and
    ``y`` (the function or a symbol for it), shorter: the additive
    constants dropped (``C1`` absorbs them), the denominators rationalised
    when that is shorter."""
    from sympy_extras.simplify.radsimp import radsimp
    kept = [t for t in Add.make_args(relation) if t.has(x) or t.has(y)]
    if kept and len(kept) < len(Add.make_args(relation)):
        relation = Add(*kept) if len(kept) > 1 else kept[0]
        relation = _tidy(relation)
    try:
        rationalised = _tidy(radsimp(relation))
    except _FAILURES:
        return relation
    if not rationalised.has(nan, zoo) and _ops(rationalised) < _ops(relation):
        return rationalised
    return relation


def _holds(equation: Basic, solution: Eq, f: AppliedUndef) -> bool:
    """Whether a solution derived here solves the equation: an explicit
    one at the real sample points where it is real
    (:func:`~sympy_extras.solvers.implicit_forms.holds_wherever_real`: the
    singular ``y = sqrt(1 - x**2)`` of ``y = x*y' + sqrt(1 + y'**2)`` is
    a solution on ``(-1, 1)``, not for complex values at ``x > 1``), an
    implicit one when
    :func:`~sympy_extras.solvers.ode.check_ode_solution_locally` does not
    refute it."""
    from .implicit_forms import holds_wherever_real
    from .ode import check_ode_solution_locally
    rhs = solution.rhs
    if solution.lhs == f and isinstance(rhs, Expr) and not rhs.has(f):
        return holds_wherever_real(equation, f, rhs)
    if not isinstance(equation, (Expr, Eq)):
        return False
    limit = None if settings.timeout is None else settings.timeout/4
    return check_ode_solution_locally(equation, solution, f, limit) is not False


def _member(general: Sequence[Basic], candidate: Expr, f: AppliedUndef) -> bool:
    """Whether the explicit ``f = candidate`` is a member of one of the
    families ``general`` (a value of its constant ``C1``, free of the
    variable, gives it)."""
    x = f.args[0]
    for solution in general:
        if not isinstance(solution, Eq) or not isinstance(solution.lhs, Expr) or \
                not isinstance(solution.rhs, Expr):
            continue
        constants = _constants_of(solution)
        if len(constants) != 1:
            continue
        C = constants[0]
        if solution.rhs == C and not solution.lhs.has(C):
            # a relation Eq(R, C1): the value of R on the candidate
            values = [_replaced(solution.lhs, {f: candidate})]
        else:
            values = _solve(_replaced(solution.lhs - solution.rhs, {f: candidate}), C,
                            None if settings.timeout is None else settings.timeout/10)
        for value in values:
            if not _tidy(value).has(x):
                return True
    return False


def _constants_of(e: Basic) -> list[Symbol]:
    """The integration constants ``C1, C2, ...`` in ``e``."""
    from ._names import is_constant_name
    return sorted((s for s in e.free_symbols if isinstance(s, Symbol) and not isinstance(s, Dummy)
                   and is_constant_name(s.name)), key=lambda s: s.name)


def clairaut_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The general solution ``y = C1*x + g(C1)`` of Clairaut's equation
    ``y = x*y' + g(y')``, followed by its singular solutions, the envelope
    of the family: ``y = x*p + g(p)`` with ``x + g'(p) = 0`` solved for
    ``p`` (each branch checked); ``None`` for another equation.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq, sqrt
    >>> from sympy_extras.solvers.first_order import clairaut_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> clairaut_ode(Eq(y, x*y.diff(x) + y.diff(x)**2), y)
    [Eq(y(x), C1**2 + C1*x), Eq(y(x), -x**2/4)]
    >>> clairaut_ode(Eq(y, x*y.diff(x) + sqrt(1 + y.diff(x)**2)), y)
    [Eq(y(x), C1*x + sqrt(C1**2 + 1)), Eq(y(x), sqrt(1 - x**2))]
    """
    aside = Aside([equation, f])
    if aside.clashing:
        apart = clairaut_ode(aside.out(equation), aside.out(f))
        return None if apart is None else aside.back(apart)
    F, x, u, p = _derivative_polynomial(equation, f)
    g = _clairaut_function(F, x, u, p)
    if g is None:
        return None
    C1 = Symbol('C1')
    general = Eq(f, C1*x + _replaced(g, {p: C1}))
    return [general] + singular_solutions(equation, f, [general])


def _clairaut_function(F: Expr, x: Symbol, u: Symbol, p: Symbol) -> Optional[Expr]:
    """``g(p)`` of Clairaut's equation ``F = 0``, ``y = x*p + g(p)``
    (``None`` for another equation)."""
    phi = _linear_solution(F, u)
    if phi is None:
        return None
    in_x = _all_coeffs(phi, x)
    if in_x is None or _degree(in_x) != 1:
        return None
    slope, g = in_x
    if _normal(slope - p) != _ZERO or g.has(x) or not g.has(p):
        return None
    return g


def _clairaut_envelope(g: Expr, x: Symbol, p: Symbol) -> list[Expr]:
    """The candidates ``y = x*p + g(p)`` with ``x + g'(p) = 0`` of the
    envelope of the lines of Clairaut's equation."""
    found: list[Expr] = []
    for value in _solve(_normal(x + g.diff(p)), p):
        candidate = _shorter_real_form(_tidy(x*value + _replaced(g, {p: value})), x)
        if not candidate.has(nan, zoo) and candidate.has(x):
            found.append(candidate)
    return found


def _special_lines(Fp: Expr, Gp: Expr, p: Symbol, x: Symbol, f: AppliedUndef) -> list[Eq]:
    """The lines ``y = p0*x + G(p0)`` of a d'Alembert-Lagrange equation
    ``y = x*F(y') + G(y')`` for the constant roots ``p0`` of ``p = F(p)``
    (the solutions with ``y'`` constant, which the linear equation for
    ``x(p)`` loses)."""
    lines: list[Eq] = []
    for p0 in _solve(_normal(p - Fp), p):
        if p0.has(x) or p0.free_symbols - (Fp.free_symbols | Gp.free_symbols):
            continue
        value = _replaced(Gp, {p: p0})
        if value.has(nan, zoo):
            continue
        line = Eq(f, _tidy(p0*x + value))
        if line not in lines:
            lines.append(line)
    return lines


def _relations_through_slope(first_integral: Expr, slope: Symbol, F: Expr, p: Symbol, u: Symbol,
                             f: AppliedUndef, C1: Symbol) -> Optional[list[Eq]]:
    """The implicit solutions ``Phi(x, P_i(x, y)) = C1`` from a first
    integral ``Phi(x, p) = C1`` in the slope ``p = y'`` (in the symbol
    ``slope``) of an equation ``F(x, y, p) = 0``, with the branches
    ``p = P_i(x, y)`` of ``F = 0`` (one or two of them: three roots or
    more are not written out); ``None`` when ``F`` is not solved for
    ``p``."""
    branches = _solve(F, p, None if settings.timeout is None else settings.timeout/4)
    if not branches or len(branches) > 2:
        return None
    relations: list[Eq] = []
    for P in branches:
        relation = _tidy(_replaced(first_integral, {slope: P}))
        if relation.has(nan, zoo) or not relation.has(u):
            continue
        relation = _tidy_relation(relation, _variable_of(f), u)
        new = Eq(_replaced(relation, {u: f}), C1)
        if new not in relations:
            relations.append(new)
    return relations or None


def dalembert_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The solutions of a d'Alembert-Lagrange equation ``y = x*F(y') +
    G(y')`` (``F(p) != p``) as implicit relations: the parametric solution
    ``x = X(p, C1)`` of :func:`lagrange_ode` solved for ``C1``, the first
    integral ``C1 = Phi(x, p)``, with ``p`` the branches ``P(x, y)`` of
    ``y = x*F(p) + G(p)`` (``Eq(Phi(x, P(x, y)), C1)``, one relation per
    branch), followed by the lines ``y = p0*x + G(p0)`` for the constant
    roots of ``p0 = F(p0)``, which the parametric solution loses. ``None``
    for another equation, or when the parametric solution is not found or
    ``y = x*F(p) + G(p)`` is not solved for ``p`` (with three roots or
    more: the parametric solution of :func:`lagrange_ode` is the answer
    then).

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.solvers.first_order import dalembert_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> for s in dalembert_ode(Eq(y, 2*x*y.diff(x) + y.diff(x)**2), y):
    ...     print(s)
    Eq((x - 2*sqrt(x**2 + y(x)))*(x + sqrt(x**2 + y(x)))**2/3, C1)
    Eq((x - sqrt(x**2 + y(x)))**2*(x + 2*sqrt(x**2 + y(x)))/3, C1)
    Eq(y(x), 0)
    """
    aside = Aside([equation, f], ('p',))
    if aside.clashing:
        apart = dalembert_ode(aside.out(equation), aside.out(f))
        return None if apart is None else aside.back(apart)
    F, x, u, p = _derivative_polynomial(equation, f)
    phi = _linear_solution(F, u)
    if phi is None:
        return None
    in_x = _all_coeffs(phi, x)
    if in_x is None or _degree(in_x) != 1:
        return None
    Fp, Gp = in_x
    if Fp.has(x) or Gp.has(x) or _normal(Fp - p) == _ZERO:
        return None
    parametric = lagrange_ode(equation, f)
    if parametric is None:
        return None
    parameter, C1 = Symbol('p'), Symbol('C1')
    curve = parametric[0]
    if not isinstance(curve, Eq) or not isinstance(curve.rhs, Expr):
        return None
    X = curve.rhs
    first_integral = _linear_solution(x - X, C1)
    if first_integral is None:
        return None
    relations = _relations_through_slope(first_integral, parameter, F, p, u, f, C1)
    if relations is None:
        return None
    solutions = [r for r in relations if _holds(equation, r, f)]
    if not solutions:
        return None
    for line in _special_lines(Fp, Gp, p, x, f):
        if line not in solutions and not _member(solutions, _expr_of(line.rhs), f) and _holds(equation, line, f):
            solutions.append(line)
    return solutions


def _variable_of(f: AppliedUndef) -> Symbol:
    x = f.args[0]
    if not isinstance(x, Symbol):
        raise ValueError("the function must depend on a symbol")
    return x


def _expr_of(e: Basic) -> Expr:
    if not isinstance(e, Expr):
        raise TypeError("%s is not an expression" % (e,))
    return e


def _slope_ode(rhs: Expr, p: Symbol, x: Symbol, taken: set[str]) -> tuple[Eq, AppliedUndef]:
    """The equation ``P' = rhs(x, P)`` with a new function ``P`` of
    ``x``."""
    from ._names import free_name
    P = Function(free_name('P', taken))(x)
    return Eq(P.diff(x), _replaced(rhs, {p: P})), P


def _solved_slopes(rhs: Expr, p: Symbol, t: Symbol, taken: set[str]) -> Optional[tuple[list[Eq], AppliedUndef]]:
    """The solutions of the first order equation ``P'(t) = rhs(t, P)`` for
    the slope (by :func:`~sympy_extras.solvers.ode.solve_ode`, checked,
    without the cases of the parameters)."""
    from .ode import solve_ode
    slope_equation, P = _slope_ode(rhs, p, t, taken)
    found = attempt(lambda: solve_ode(slope_equation, P, special_values=False), settings.timeout, native=True)
    if not found:
        return None
    return found, P


def solvable_for_y_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The general solution of an equation solvable for ``y``, ``y =
    phi(x, y')``, which is neither Clairaut's nor d'Alembert's: its
    derivative is the first order equation ``p' = (p - phi_x)/phi_p`` for
    the slope ``p = y'``, solved by
    :func:`~sympy_extras.solvers.ode.solve_ode`; an explicit slope ``p =
    P(x, C1)`` gives ``y = phi(x, P(x, C1))``, an implicit one ``Phi(x, p)
    = C1`` the relation ``Phi(x, p(x, y)) = C1`` through the branches of
    ``y = phi(x, p)`` (one or two). ``None`` otherwise.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.functions import cos, sin
    >>> from sympy_extras.solvers.first_order import solvable_for_y_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> p = y.diff(x)
    >>> for s in solvable_for_y_ode(Eq(y, p*sin(p) + cos(p)), y):
    ...     print(s)
    Eq(y(x), -sqrt(1 - (C1 + x)**2) - (C1 + x)*(asin(C1 + x) - pi))
    Eq(y(x), sqrt(1 - (C1 + x)**2) + (C1 + x)*asin(C1 + x))

    The slope is ``asin(C1 + x)`` or ``pi - asin(C1 + x)``: each branch is
    real for ``|C1 + x| <= 1`` only.
    """
    aside = Aside([equation, f], ('P',))
    if aside.clashing:
        apart = solvable_for_y_ode(aside.out(equation), aside.out(f))
        return None if apart is None else aside.back(apart)
    F, x, u, p = _derivative_polynomial(equation, f)
    phi = _linear_solution(F, u)
    if phi is None or not phi.has(p):
        return None
    in_x = _all_coeffs(phi, x)
    if in_x is not None and _degree(in_x) == 1:
        return None   # Clairaut's and d'Alembert's equations
    phi_p = _normal(phi.diff(p))
    if phi_p == _ZERO:
        return None
    from ._names import names_in
    taken = names_in([_as_zero(equation), f])
    solved = _solved_slopes(_normal((p - phi.diff(x))/phi_p), p, x, taken)
    if solved is None:
        return None
    slopes, P = solved
    solutions: list[Eq] = []
    for slope in slopes:
        lhs, rhs = slope.lhs, slope.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs, Expr):
            continue
        if lhs == P and not rhs.has(P):
            if not rhs.has(Symbol('C1')):
                continue
            candidate = Eq(f, _tidy(_replaced(phi, {p: rhs})))
            if candidate not in solutions and _holds(equation, candidate, f):
                solutions.append(candidate)
            continue
        first_integral = _linear_solution(_replaced(lhs - rhs, {P: p}), Symbol('C1'))
        if first_integral is None:
            continue
        relations = _relations_through_slope(first_integral, p, F, p, u, f, Symbol('C1'))
        for relation in relations or []:
            if relation not in solutions and _holds(equation, relation, f):
                solutions.append(relation)
    return solutions or None


def solvable_for_x_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The general solution of an equation solvable for ``x``, ``x =
    psi(y, y')``: its derivative with respect to ``y`` is the first order
    equation ``dp/dy = (1/p - psi_y)/psi_p`` for the slope ``p``, solved
    by :func:`~sympy_extras.solvers.ode.solve_ode`; an explicit slope ``p
    = P(y, C1)`` gives the relation ``x = psi(y, P(y, C1))``, an implicit
    one ``Phi(y, p) = C1`` the relation ``Phi(y, p(x, y)) = C1`` through
    the branches of ``x = psi(y, p)`` (one or two). ``None`` otherwise.
    """
    aside = Aside([equation, f], ('P', 't'))
    if aside.clashing:
        apart = solvable_for_x_ode(aside.out(equation), aside.out(f))
        return None if apart is None else aside.back(apart)
    F, x, u, p = _derivative_polynomial(equation, f)
    psi = _linear_solution(F, x)
    if psi is None or not psi.has(p):
        return None
    psi_p = _normal(psi.diff(p))
    if psi_p == _ZERO:
        return None
    from ._names import free_name, names_in
    taken = names_in([_as_zero(equation), f])
    t = Symbol(free_name('t', taken))
    rhs = _replaced(_normal((1/p - psi.diff(u))/psi_p), {u: t})
    solved = _solved_slopes(rhs, p, t, taken | {t.name})
    if solved is None:
        return None
    slopes, P = solved
    C1 = Symbol('C1')
    solutions: list[Eq] = []
    for slope in slopes:
        lhs, rhs_ = slope.lhs, slope.rhs
        if not isinstance(lhs, Expr) or not isinstance(rhs_, Expr):
            continue
        if lhs == P and not rhs_.has(P):
            if not rhs_.has(C1):
                continue
            relation = Eq(x, _tidy(_replaced(_replaced(psi, {p: _replaced(rhs_, {t: u})}), {u: f})))
            if relation not in solutions and _holds(equation, relation, f):
                solutions.append(relation)
            continue
        first_integral = _linear_solution(_replaced(lhs - rhs_, {P: p}), C1)
        if first_integral is None:
            continue
        relations = _relations_through_slope(_replaced(first_integral, {t: u}), p, F, p, u, f, C1)
        for relation in relations or []:
            if relation not in solutions and _holds(equation, relation, f):
                solutions.append(relation)
    return solutions or None


def singular_solutions(equation: Basic, f: AppliedUndef, general: Sequence[Basic] = ()) -> list[Eq]:
    """The singular solutions of a first order equation ``F(x, y, y') =
    0`` which is not of degree one in ``y'``: the curves of its
    ``p``-discriminant (the resultant of ``F`` and ``dF/dp`` in ``p``, for
    ``F`` polynomial in ``p``; for Clairaut's equation ``y = x*p + g(p)``
    with another ``g`` the envelope ``x + g'(p) = 0``), solved for ``y``,
    which solve the equation where they are real and are no member of the
    families ``general`` (no value of their constant gives them). Every
    candidate is checked; ``[]`` when there is none.

    Examples
    ========

    >>> from sympy_extras.core import Eq, Function, Symbol
    >>> from sympy_extras.solvers.first_order import singular_solutions
    >>> x, C1 = Symbol('x'), Symbol('C1')
    >>> y = Function('y')(x)
    >>> singular_solutions(y.diff(x)**2 - 4*y, y, [Eq(y, (C1 + x)**2)])
    [Eq(y(x), 0)]
    >>> singular_solutions(y.diff(x)**3 - 4*x*y*y.diff(x) + 8*y**2, y, [Eq(y, C1*(x - C1)**2)])
    [Eq(y(x), 4*x**3/27)]
    """
    from sympy_extras.polys.polytools import factor_list, resultant
    aside = Aside([equation, f])
    if aside.clashing:
        return aside.back(singular_solutions(aside.out(equation), aside.out(f), [aside.out(g) for g in general]))
    F, x, u, p = _derivative_polynomial(equation, f)
    if not _not_solved_for_derivative(F, p):
        return []
    candidates: list[Expr] = []
    numerator, _ = _normal(F).as_numer_denom()
    if _all_coeffs(numerator, p) is not None:
        try:
            discriminant = resultant(numerator, numerator.diff(p), p)
            _, factors = factor_list(discriminant)
        except _FAILURES:
            factors = []
        for factor_, _ in factors:
            if factor_.has(u):
                candidates += [_shorter_real_form(_tidy(value), x)
                               for value in _solve(factor_, u, None if settings.timeout is None else settings.timeout/4)]
    else:
        # not polynomial in p (y = x*p + sqrt(1 + p**2)): the envelope of Clairaut's lines
        g = _clairaut_function(F, x, u, p)
        if g is not None:
            candidates = _clairaut_envelope(g, x, p)
    found: list[Eq] = []
    for candidate in candidates:
        if candidate.has(nan, zoo):
            continue
        singular = Eq(f, candidate)
        known = [s.rhs for s in list(general) + found if isinstance(s, Eq) and s.lhs == f
                 and isinstance(s.rhs, Expr) and not _constants_of(s.rhs)]
        if any(_same_real_function(candidate, k, x) for k in known):
            continue
        if _member(general, candidate, f) or not _holds(equation, singular, f):
            continue
        found.append(singular)
    return found


def higher_degree_ode(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The solutions of a first order equation which is not of degree one
    in ``y'``: Clairaut's equation (:func:`clairaut_ode`, with the
    envelope), d'Alembert-Lagrange equations (:func:`dalembert_ode`, with
    the lines), the equations solvable for ``y``
    (:func:`solvable_for_y_ode`) or for ``x`` (:func:`solvable_for_x_ode`),
    then the singular solutions which these miss
    (:func:`singular_solutions`); ``None`` when none applies.

    Examples
    ========

    >>> from sympy_extras.core import Function, Symbol, Eq
    >>> from sympy_extras.solvers.first_order import higher_degree_ode
    >>> x = Symbol('x')
    >>> y = Function('y')(x)
    >>> higher_degree_ode(Eq(y, x*y.diff(x) + 1/y.diff(x)), y)
    [Eq(y(x), C1*x + 1/C1), Eq(y(x), -2*sqrt(x)), Eq(y(x), 2*sqrt(x))]
    """
    F, x, u, p = _derivative_polynomial(equation, f)
    if not _not_solved_for_derivative(F, p):
        return None
    methods: tuple[Callable[[Basic, AppliedUndef], Optional[list[Eq]]], ...] = (
        clairaut_ode, dalembert_ode, solvable_for_y_ode, solvable_for_x_ode)
    for method in methods:
        found = attempt(lambda: method(equation, f), settings.timeout, native=True)
        if found:
            for singular in singular_solutions(equation, f, found):
                if singular not in found:
                    found.append(singular)
            return found
    return None


def first_order_solutions(equation: Basic, f: AppliedUndef) -> Optional[list[Eq]]:
    """The solutions of a first order equation by the solvers of this
    module: :func:`higher_degree_ode` for an equation not of degree one in
    ``y'``, else :func:`dsolve_first_order` without its cases (a
    parametric solution is left out: it is no ``Eq``). ``None`` when none
    is found."""
    F, x, u, p = _derivative_polynomial(equation, f)
    if _not_solved_for_derivative(F, p):
        return higher_degree_ode(equation, f)
    found = dsolve_first_order(equation, f, special_values=False)
    return [found] if isinstance(found, Eq) else None


def completed_solutions(equation: Basic, solutions: Sequence[Eq], f: AppliedUndef,
                        explicit: bool = True) -> list[Eq]:
    """The solutions of a first order equation as :func:`~sympy_extras.solvers.ode.solve_ode`
    returns them: the implicit ones made explicit where every branch
    solves the equation wherever it is defined
    (:func:`~sympy_extras.solvers.implicit_forms.explicit_forms`; not
    with ``explicit=False``), and,
    for an equation not of degree one in ``y'``, its singular solutions
    after the general ones (:func:`singular_solutions`). Solutions of
    another order, and an empty list, are returned as they are."""
    from .implicit_forms import explicit_forms
    if not solutions:
        return list(solutions)
    try:
        F, x, u, p = _derivative_polynomial(equation, f)
    except ValueError:
        return list(solutions)
    found = explicit_forms(equation, solutions, f) if explicit else list(solutions)
    # (the singular solutions are looked for once: the solvers of this module list them already)
    if _not_solved_for_derivative(F, p) and all(_constants_of(s) for s in found):
        for singular in singular_solutions(equation, f, found):
            if singular not in found:
                found.append(singular)
    return found
