"""Solvers round, task PDE: first order linear and quasilinear equations by
characteristics with their Cauchy problems, constant coefficient operators,
classification and canonical forms, separation of variables, Charpit's
general method, and the front end ``pdsolve``.

Every solution is checked independently of the module: the residual of
the equation is evaluated by SymPy at random rational points, with
concrete functions for the arbitrary ones (an implicit solution `G(x, u) =
0` by implicit differentiation, identically in `x` and `u`). On the code
before the round none of these functions existed (``pdsolve``,
``pdsolve_first_order``, ``cauchy_problem``, ...), or (Charpit) they
returned ``None``.
"""
from __future__ import annotations

import random
from typing import Callable, Union

import sympy

from sympy_extras.core import Eq, Function, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import AppliedUndef, UndefinedFunction
from sympy_extras.core.logic import BooleanTrue
from sympy_extras.functions import cos, exp, sin
from sympy_extras._typing_sympy import as_expr, as_symbol, free_symbols
from sympy_extras.interop import to_sympy
from sympy_extras.solvers.charpit import complete_integral
from sympy_extras.solvers.pde import pdsolve
from sympy_extras.solvers.pde_common import arbitrary_functions, check_implicit, isolated_root
from sympy_extras.solvers.pde_constant import (exponential_solutions, linear_factors, particular_solution,
                                                pdsolve_constant)
from sympy_extras.solvers.pde_first_order import (cauchy_problem, first_integrals, pdsolve_first_order,
                                                   polynomial_first_integrals)
from sympy_extras.solvers.pde_second_order import canonical_form, classify_pde, pdsolve_second_order
from sympy_extras.solvers.pde_separation import product_solutions, separate_variables

x, y, z, t, r, th = Symbol('x'), Symbol('y'), Symbol('z'), Symbol('t'), Symbol('r'), Symbol('theta')
c = Symbol('c', positive=True)
k = Symbol('k')
u = Function('u')(x, y)
w = Function('u')(x, t)
v3 = Function('u')(x, y, z)
ux, uy = u.diff(x), u.diff(y)
wx, wt = w.diff(x), w.diff(t)


# ---------------------------------------------------------------------------
# the independent oracle (SymPy, mpmath)

#: values of the symbols, in the form SymPy's subs takes
Point = dict[Union[sympy.Basic, complex], Union[sympy.Expr, complex]]

def _concrete(e: sympy.Expr, unknown: str) -> sympy.Expr:
    """``e`` with every undefined function but the unknown replaced by a
    concrete one."""
    makers: list[Callable[[sympy.Expr], sympy.Expr]] = [
        lambda s: sympy.sin(s) + s**2/3, lambda s: sympy.exp(s/2) + s, lambda s: sympy.cos(2*s) + s**3/5,
        lambda s: sympy.atan(s) + 1, lambda s: s**4/7 - s]
    applied = [f for f in e.atoms(sympy.core.function.AppliedUndef) if str(f.func) != unknown]
    names = sorted({str(f.func) for f in applied})
    result = e
    for i, name in enumerate(names):
        g = makers[i % len(makers)]
        arity = next(len(f.args) for f in applied if str(f.func) == name)
        dummies = [sympy.Dummy('s%d' % j) for j in range(arity)]
        body = sympy.Add(*[g(s)*(j + 1) for j, s in enumerate(dummies)]) + dummies[0]*dummies[-1]
        result = as_expr(result.replace(sympy.Function(name), sympy.Lambda(tuple(dummies), body)))
    return as_expr(result.doit())


def _sympy(e: Basic) -> sympy.Expr:
    return as_expr(to_sympy(e))


def _variables(f: AppliedUndef) -> list[sympy.Symbol]:
    return [as_symbol(to_sympy(a)) for a in f.args]


def _points(variables: list[sympy.Symbol], seed: int, count: int = 3) -> list[Point]:
    rnd = random.Random(seed)
    result: list[Point] = []
    for _ in range(count):
        result.append({v: sympy.Rational(rnd.randint(11, 97), rnd.randint(13, 41)) for v in variables})
    return result


def _small(value: sympy.Expr) -> bool:
    number = complex(sympy.N(value, 40))
    return abs(number) < 1e-25


def _parameters(e: sympy.Expr, variables: list[sympy.Symbol], seed: int) -> Point:
    rnd = random.Random(seed + 7)
    others = sorted(free_symbols(e) - set(variables), key=str)
    result: Point = {}
    for s in others:
        result[s] = sympy.Rational(rnd.randint(11, 57), rnd.randint(13, 31))
    return result


def residual_vanishes(equation: Expr, f: AppliedUndef, value: Expr, seed: int = 1) -> bool:
    """Whether ``f = value`` solves the equation at random points."""
    pde, fs = _sympy(equation), _sympy(f)
    concrete = _concrete(_sympy(value), str(f.function))
    e = as_expr(pde.subs(fs, concrete).doit())
    variables = _variables(f)
    e = as_expr(e.subs(_parameters(e, variables, seed)))
    return all(_small(as_expr(e.subs(point))) for point in _points(variables, seed))


def implicit_vanishes(equation: Expr, f: AppliedUndef, relation: Eq, seed: int = 1) -> bool:
    """Whether the relation ``lhs = rhs`` (with ``f`` in it) defines
    solutions of a first order equation: `u_{x_i} = -G_{x_i}/G_u`
    substituted, identically in the variables and `u`."""
    fs = _sympy(f)
    U = sympy.Dummy('U')
    G = as_expr(_concrete(_sympy(relation.lhs - relation.rhs), str(f.function)).subs(fs, U))
    pde = _sympy(equation)
    variables = _variables(f)
    derivatives = {fs.diff(v): -G.diff(v)/G.diff(U) for v in variables}
    e = as_expr(as_expr(pde.subs(derivatives)).subs(fs, U))*G.diff(U)
    e = as_expr(e.subs(_parameters(e, variables + [U], seed)))
    return all(_small(as_expr(e.subs(point))) for point in _points(variables + [U], seed))


def arbitrary(e: Basic, f: AppliedUndef) -> set[UndefinedFunction]:
    return {g.function for g in e.atoms(AppliedUndef) if isinstance(g, AppliedUndef) and g.function != f.function}


def _one(solutions: list[Eq]) -> Eq:
    assert len(solutions) == 1, solutions
    return solutions[0]


# ---------------------------------------------------------------------------
# first order linear and quasilinear equations

def test_first_order_linear_general_solutions() -> None:
    # (none had a general solution before: pdsolve_lie found particular ones, or timed out on u_x + u_y = x*y)
    cases: list[tuple[Expr, AppliedUndef]] = [
        (ux + uy - x*y, u), (x*ux + y*uy - x**2 - y**2, u), (ux + uy - exp(x + y), u), (x*ux - y*uy - x*y, u),
        ((1 + x**2)*ux + uy, u), (exp(x)*ux + uy, u), (wt + c*wx, w), (ux + x*uy - y*u, u),
        (3*ux + 4*uy + 2*u, u), (y*ux - x*uy, u), (x*ux + y*uy - u, u)]
    for equation, f in cases:
        solution = _one(pdsolve_first_order(equation, f))
        assert solution.lhs == f
        assert len(arbitrary(solution.rhs, f)) == 1
        assert residual_vanishes(equation, f, solution.rhs), equation


def test_first_order_three_variables() -> None:
    for equation in (v3.diff(x) + v3.diff(y) + v3.diff(z), x*v3.diff(x) + y*v3.diff(y) + z*v3.diff(z),
                     x*v3.diff(x) + y*v3.diff(y) + z*v3.diff(z) - 3*v3):
        solution = _one(pdsolve_first_order(equation, v3))
        (F,) = arbitrary(solution.rhs, v3)
        # one arbitrary function of two invariants
        assert all(len(g.args) == 2 for g in solution.rhs.atoms(AppliedUndef)
                   if isinstance(g, AppliedUndef) and g.function == F)
        assert residual_vanishes(equation, v3, solution.rhs)


def test_quasilinear_explicit_and_implicit() -> None:
    for equation in (x*ux + y*uy - u**2, ux + uy - u**2, x*ux + y*uy - u*(1 + u)):
        solution = _one(pdsolve_first_order(equation, u))
        assert solution.lhs == u and not solution.rhs.has(u)
        assert residual_vanishes(equation, u, solution.rhs)
    # implicit: u = F(x - u*y) for the inviscid Burgers equation; x + y + u = F(...) for a Lagrange equation with
    # the multipliers (1, 1, 1) and (x, y, u) (polynomial first integrals)
    for equation in (u*ux + uy, (y - u)*ux + (u - x)*uy - (x - y), wt + w*wx):
        f = w if equation.has(t) else u
        solution = _one(pdsolve_first_order(equation, f))
        assert implicit_vanishes(equation, f, solution)
        assert check_implicit(equation, f, solution.lhs - solution.rhs)


def test_polynomial_first_integrals() -> None:
    U = Symbol('U')
    found = polynomial_first_integrals([y - U, U - x, x - y], [x, y, U])
    assert U + x + y in found
    # every one is a first integral (checked by hand: the Lie derivative)
    from sympy_extras.core import diff, expand
    for phi in found:
        assert expand((y - U)*diff(phi, x) + (U - x)*diff(phi, y) + (x - y)*diff(phi, U)) == 0
    assert first_integrals([y, -x], [x, y]) is not None


def test_cauchy_problems() -> None:
    # (the Cauchy problem had no API before)
    cases: list[tuple[Expr, AppliedUndef, dict[Expr, Expr], Expr]] = [
        (ux + uy, u, {u.subs(y, 0): sin(x)}, sin(x - y)),
        (wt + 2*wx, w, {w.subs(t, 0): exp(-x**2)}, exp(-(x - 2*t)**2)),
        (x*ux + y*uy - 2*u, u, {u.subs(y, 1): x}, x*y),
        (wt + w*wx, w, {w.subs(t, 0): x}, x/(1 + t)),
        (ux + uy - u, u, {u.subs(y, 0): cos(x)}, exp(y)*cos(x - y)),
        (ux + 2*x*uy, u, {u.subs(x, 0): y**2}, (y - x**2)**2),
    ]
    for equation, f, ics, expected in cases:
        solution = _one(cauchy_problem(equation, f, ics))
        difference = sympy.simplify(to_sympy(solution.rhs - expected))
        assert difference == 0, (solution, expected)
    # data on a curve: u = 1 + s on the parabola (s, s**2) for u_x + u_y = 0: F(y - x) with F(s**2 - s) = 1 + s
    # has no single-valued F (s**2 - s is not one to one); on the line (s, -s), F(-2*s) = s gives u = (x - y)/2
    s = Symbol('s')
    curve: dict[Expr, Expr] = {Function('u')(s, -s): s}
    solution = _one(cauchy_problem(ux + uy, u, curve))
    assert sympy.simplify(to_sympy(solution.rhs - (x - y)/2)) == 0


def test_cauchy_problem_branch_is_refused() -> None:
    # u is a function of x**2 + y**2 and the data u(x, 0) = x odd: no solution (a sqrt(x**2) branch would hold
    # for x > 0 only); nothing is returned
    assert cauchy_problem(y*ux - x*uy, u, {u.subs(y, 0): x}) == []
    # the even data have the solution
    solution = _one(cauchy_problem(y*ux - x*uy, u, {u.subs(y, 0): x**2}))
    assert sympy.expand(to_sympy(solution.rhs)) == sympy.expand(to_sympy(x**2 + y**2))


# ---------------------------------------------------------------------------
# constant coefficients

def test_constant_coefficient_general_solutions() -> None:
    # (pdsolve_lie found particular invariant solutions only, or timed out)
    cases: list[tuple[Expr, AppliedUndef, int]] = [
        (wt.diff(t) - c**2*wx.diff(x), w, 2), (u.diff(x, 2) - u.diff(y, 2), u, 2), (u.diff(x, y), u, 2),
        (u.diff(x, 2) + 2*u.diff(x, y) - 3*u.diff(y, 2), u, 2), (u.diff(x, 2) - 2*u.diff(x, y) + u.diff(y, 2), u, 2),
        (u.diff(x, 2) + u.diff(y, 2), u, 2), (u.diff(x, y) + ux, u, 2), (u.diff(x, y) + 2*ux + 3*uy + 6*u, u, 2),
        (w.diff(t, 2) - w.diff(x, 2) - 1, w, 2), (u.diff(x, 2) - u.diff(y, 2) - ux + uy, u, 2),
        (u.diff(x, y) - x*y, u, 2), (w.diff(t, 2) - 4*w.diff(x, 2) - sin(x), w, 2),
        (u.diff(x, 4) + 2*u.diff(x, 2, y, 2) + u.diff(y, 4), u, 4),
        (u.diff(x, 3) - 3*u.diff(x, 2, y) + 3*u.diff(x, y, 2) - u.diff(y, 3), u, 3),
        (u.diff(x, 3) - u.diff(y, 3), u, 3),
    ]
    for equation, f, order in cases:
        solution = _one(pdsolve_constant(equation, f))
        assert len(arbitrary(solution.rhs, f)) == order, solution
        assert residual_vanishes(equation, f, solution.rhs), equation


def test_wave_equation_dalembert() -> None:
    solution = _one(pdsolve(w.diff(t, 2) - c**2*w.diff(x, 2), w))
    F, G = arbitrary_functions(set(), 2)
    assert solution.rhs == F(x + c*t) + G(x - c*t)


def test_linear_factors() -> None:
    p, q = Symbol('p'), Symbol('q')
    assert linear_factors(q - p**2, [p, q]) is None
    factors = linear_factors(p**2 + q**2, [p, q])
    assert factors is not None and sorted(str(f.a) for f in factors) == ['(1, -I)', '(1, I)']


def test_exponential_and_particular_solutions() -> None:
    for equation in (wt - w.diff(x, 2), w.diff(t, 2) - w.diff(x, 2) + w):
        found = exponential_solutions(equation, w)
        assert found
        for s in found:
            assert residual_vanishes(equation, w, s.rhs)
    # resonance: exp(x + t) solves the heat equation, the particular solution is t*exp(x + t)
    equation = wt - w.diff(x, 2) - exp(x + t)
    value = particular_solution(equation, w)
    assert value is not None and residual_vanishes(equation, w, value)
    equation = w.diff(t, 2) - w.diff(x, 2) - x*exp(x)*cos(t)
    value = particular_solution(equation, w)
    assert value is not None and residual_vanishes(equation, w, value)


# ---------------------------------------------------------------------------
# second order equations: classification, canonical forms, general solutions

def test_classification() -> None:
    found = classify_pde(u.diff(x, 2) + x*u.diff(y, 2), u)
    assert dict(found.regions) == {'hyperbolic': x < 0, 'parabolic': Eq(x, 0), 'elliptic': x > 0}
    found = classify_pde(y**2*u.diff(x, 2) - x**2*u.diff(y, 2), u)
    assert [kind for kind, _ in found.regions] == ['hyperbolic', 'parabolic']
    assert classify_pde(u.diff(x, 2) + 4*u.diff(x, y) + 4*u.diff(y, 2), u).kind() == 'parabolic'
    assert classify_pde(wt - w.diff(x, 2), w).kind() == 'parabolic'
    assert classify_pde(u.diff(x, 2) + u.diff(x, y) + u.diff(y, 2), u).kind() == 'elliptic'
    v = Function('v')(x, y, z, t)
    assert classify_pde(v.diff(t, 2) - v.diff(x, 2) - v.diff(y, 2) - v.diff(z, 2), v).kind() == 'hyperbolic'
    assert classify_pde(v.diff(x, 2) + v.diff(y, 2) + v.diff(z, 2) + v.diff(t, 2), v).kind() == 'elliptic'
    assert classify_pde(v.diff(x, 2) + v.diff(y, 2) - v.diff(z, 2) - v.diff(t, 2), v).kind() == 'ultrahyperbolic'
    assert classify_pde(v.diff(x, 2) + v.diff(y, 2) + v.diff(z, 2) - v.diff(t), v).kind() == 'parabolic'
    assert isinstance(classify_pde(u.diff(x, 2) - u.diff(y, 2), u).regions[0][1], BooleanTrue)


def test_canonical_forms() -> None:
    form = canonical_form(x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u)
    assert form.kind == 'hyperbolic' and form.inverted
    s, q = form.variables
    # the canonical form is v_{s q} - v_s/(2 q) with s = y/x, q = x*y: check it on the solutions of the
    # original equation F(x*y) and sqrt(x*y)*G(y/x): v = F(q) and v = sqrt(q)*G(s)
    from sympy_extras.core import diff, sqrt
    from sympy_extras.simplify.simplify import simplify
    F, G = Function('F'), Function('G')
    for value in (F(q), sqrt(q)*G(s)):
        derivative = {form.v.diff(s, q): diff(value, s, q), form.v.diff(s): diff(value, s),
                      form.v.diff(q): diff(value, q), form.v: value}
        residual = form.equation.xreplace(derivative)
        assert simplify(residual.doit()) == 0
    form = canonical_form(u.diff(x, 2) + 2*u.diff(x, y) + 5*u.diff(y, 2) + ux, u)
    assert form.kind == 'elliptic'
    form = canonical_form(x**2*u.diff(x, 2) + 2*x*y*u.diff(x, y) + y**2*u.diff(y, 2), u)
    assert form.kind == 'parabolic'
    # Tricomi's equation in its hyperbolic half plane
    form = canonical_form(y*u.diff(x, 2) + u.diff(y, 2), u, 'hyperbolic')
    assert form.inverted
    # hyperbolic and elliptic in two regions: the kind must be given
    try:
        canonical_form(y*u.diff(x, 2) + u.diff(y, 2), u)
    except ValueError:
        pass
    else:
        raise AssertionError('ValueError not raised')


def test_second_order_variable_coefficients() -> None:
    cases = [x**2*u.diff(x, 2) - y**2*u.diff(y, 2), x**2*u.diff(x, 2) + 2*x*y*u.diff(x, y) + y**2*u.diff(y, 2),
             u.diff(x, y) + y*ux, u.diff(x, 2) - x**2*u.diff(y, 2) - ux/x]
    for equation in cases:
        solution = _one(pdsolve_second_order(equation, u))
        assert len(arbitrary(solution.rhs, u)) == 2
        assert residual_vanishes(equation, u, solution.rhs), equation


# ---------------------------------------------------------------------------
# separation of variables

def test_separation_of_variables() -> None:
    lam = Symbol('lambda')
    found = separate_variables(wt - k*w.diff(x, 2), w)
    assert found is not None and found.constants == [lam]
    X, T = found.functions
    assert found.equations == [X.diff(x, 2) + lam*X, -T.diff(t)/k - lam*T]
    pol = Function('u')(r, th)
    found = separate_variables(pol.diff(r, 2) + pol.diff(r)/r + pol.diff(th, 2)/r**2, pol)
    assert found is not None
    R, Theta = found.functions
    assert found.equations == [r**2*R.diff(r, 2) + r*R.diff(r) + lam*R, Theta.diff(th, 2) - lam*Theta]
    # the product of the cases of R (r**sqrt(-lambda)) and Theta was not proved by substitution: the
    # separation and each factor are checked instead
    polar = pol.diff(r, 2) + pol.diff(r)/r + pol.diff(th, 2)/r**2
    solutions = product_solutions(polar, pol)
    assert solutions and residual_vanishes(polar, pol, solutions[0].rhs)
    v = Function('v')(x, y, z)
    found = separate_variables(v.diff(x, 2) + v.diff(y, 2) + v.diff(z, 2), v)
    assert found is not None and len(found.functions) == 3 and len(found.constants) == 2
    assert separate_variables(u.diff(x, y) + u, u) is None
    found = separate_variables(w.diff(x)**2 + wt, w, kind='sum')
    assert found is not None and found.kind == 'sum'
    for equation in (wt - k*w.diff(x, 2), w.diff(t, 2) - c**2*w.diff(x, 2), wt - w.diff(x, 2) - w):
        solutions = product_solutions(equation, w)
        assert solutions
        assert residual_vanishes(equation, w, solutions[0].rhs)


# ---------------------------------------------------------------------------
# Charpit's general method

def test_charpit_general_method() -> None:
    a, b = Symbol('a'), Symbol('b')
    # (complete_integral returned None: no standard form; a first integral of Charpit's system on F = 0 is
    # found, p/x for p*q = x*y, p for x*y*p + p*q + q*y = y*u, and du = p dx + q dy integrated by Mayer's
    # method when p, q depend on u)
    for equation in (ux*uy - x*y, x*y*ux + ux*uy + uy*y - y*u):
        found = complete_integral(equation, u)
        assert found is not None, equation
        values = {a: Rational(3, 7), b: Rational(2, 5)}
        assert residual_vanishes(equation, u, found.rhs.subs(values)), found
        assert found.rhs.has(a) and found.rhs.has(b)
    # (returned None: Mayer's second equation C' = sqrt((C - a)/y) was not solved; the power of the
    # product is split, sqrt(C - a)*sqrt(1/y), and the result verified)
    equation = x*ux**2 + y*uy**2 - u
    found = complete_integral(equation, u)
    assert found is not None
    assert residual_vanishes(equation, u, found.rhs.subs({a: Rational(3, 7), b: Rational(2, 5)}))
    assert found.rhs.has(a) and found.rhs.has(b)


def test_charpit_single_real_root() -> None:
    a, b = Symbol('a'), Symbol('b')
    # (took 158 s: the native solve of log(u)*sqrt(a**2 + 1) = x + a*y + b for u; the variable appears once
    # under one to one functions, and its root is taken at once)
    from sympy_extras._timeout import clock
    from sympy_extras.settings import settings
    equation = ux**2 + uy**2 - u**2
    started = clock()
    found = complete_integral(equation, u)
    assert clock() - started < 20*settings.time_scale
    assert found is not None
    assert residual_vanishes(equation, u, found.rhs.subs({a: Rational(3, 7), b: Rational(2, 5)}))
    # a power with several roots: no shortcut; a principal root has one inverse
    s = Symbol('s')
    assert isolated_root(s**2 - x, s, injective=True) is None
    assert isolated_root(s**3 - x, s, injective=True) is None
    assert isolated_root(s**Rational(1, 3) - x, s, injective=True) == x**3


# ---------------------------------------------------------------------------
# the front end and helpers

def test_pdsolve_front_end() -> None:
    assert len(arbitrary(_one(pdsolve(wt + c*wx, w)).rhs, w)) == 1
    solution = _one(pdsolve(wt + c*wx, w, ics={w.subs(t, 0): sin(x)}))
    assert sympy.simplify(to_sympy(solution.rhs - sin(x - c*t))) == 0
    solution = _one(pdsolve(ux*uy - u, u))
    assert residual_vanishes(ux*uy - u, u, solution.rhs.subs({Symbol('a'): 2, Symbol('b'): 3}))
    solution = _one(pdsolve(u.diff(x, 2) - u.diff(y, 2), u))
    assert residual_vanishes(u.diff(x, 2) - u.diff(y, 2), u, solution.rhs)
    solution = _one(pdsolve(x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u))
    assert residual_vanishes(x**2*u.diff(x, 2) - y**2*u.diff(y, 2), u, solution.rhs)
    # no method: nothing, not an error
    assert pdsolve(wt - w.diff(x, 2), w) == []


def test_isolated_root_and_names() -> None:
    s = Symbol('s')
    root = isolated_root(x + 4*(-y)**Rational(3, 2)/3 - s, y)
    assert root is not None
    assert sympy.simplify(to_sympy((x + 4*(-root)**Rational(3, 2)/3 - s).subs({x: 1, s: 3}))) == 0
    assert isolated_root(y**2 + y - s, y) is None
    assert [f.name for f in arbitrary_functions({'G'}, 3)] == ['F', 'H', 'K']
