"""Published point symmetries of equations with arbitrary functions of
compound arguments, of coupled systems and of equations with symbolic
powers (issue #76), and perturbed vector fields, which are no symmetries.

The equations and generators are those of A. D. Polyanin's EqWorld
(ordinary differential equations, 3.4-3.50), of the CRC Handbook of Lie
Group Analysis of Differential Equations (N. H. Ibragimov, ed.), volumes 1
and 2, and of A. D. Polyanin and V. F. Zaitsev, Handbook of Exact Solutions
for Ordinary Differential Equations; all of them, the perturbed ones too,
were checked numerically with concrete functions for the arbitrary ones
(the prolongation written with the characteristic, 40 digits).
"""
from __future__ import annotations

from typing import Final, Sequence

from sympy_extras.core import AppliedUndef, Derivative, Eq, Expr, Function, Rational, Subs, Symbol, diff, expand
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import ExprLike, to_expr
from sympy_extras.functions import cos, cosh, exp, sin, sinh, sqrt
from sympy_extras.simplify.simplify import simplify
from sympy_extras.solvers import lie_sympy
from sympy_extras.solvers.lie import (JetSpace, Symmetry, check_symmetry, determining_system, infinitesimal_condition,
    leading_derivatives, symmetries, _vanishes)
from sympy_extras.solvers.ode import check_ode_solution
from sympy_extras.solvers.pde import check_pde_solution
from sympy_extras.solvers.undefinedpartials import UndefinedPartials

x, t, z, xi, et = [Symbol(name) for name in ['x', 't', 'z', 'xi', 'et']]
a, b, c, k, m, n, A = [Symbol(name) for name in 'abckmnA']
lam, mu, nu = Symbol('lam'), Symbol('mu'), Symbol('nu')
f, g, h, psi = Function('f'), Function('g'), Function('h'), Function('psi')
y = Function('y')(x)
u, v, r, p = [Function(name)(x, t) for name in 'uvrp']
# the coordinates of the jet spaces
Y, U, V, R, P = [Symbol(name) for name in 'yuvrp']
y1, y2 = y.diff(x), y.diff(x, 2)


class Case:
    """Equations, their dependent variables, the published generators and
    vector fields which are no symmetries (the coefficients of the
    independent variables, then those of the dependent ones)."""

    def __init__(self, name: str, equations: Sequence[Expr], functions: Sequence[AppliedUndef],
                 generators: Sequence[Sequence[ExprLike]], perturbed: Sequence[Sequence[ExprLike]]) -> None:
        self.name: Final[str] = name
        self.equations: Final[list[Expr]] = list(equations)
        self.functions: Final[list[AppliedUndef]] = list(functions)
        self.generators: Final[Sequence[Sequence[ExprLike]]] = generators
        self.perturbed: Final[Sequence[Sequence[ExprLike]]] = perturbed


def _ode(name: str, equation: Expr, generators: Sequence[Sequence[ExprLike]],
         perturbed: Sequence[Sequence[ExprLike]]) -> Case:
    return Case(name, [equation], [y], generators, perturbed)


S = a*x**2 + b*x + c

ISSUE_76 = [
    _ode("EqWorld 3.4", y2 - f(a*y + b*x + c), [(-a/b, 1)], [(a/b, 1), (-2*a/b, 1), (-a/b, 1 + x*Y)]),
    _ode("EqWorld 3.5", y2 - f(a*x**2 + b*x + c + y), [(-1, 2*a*x + b)], [(-2, 2*a*x + b), (-1, a*x + b)]),
    _ode("EqWorld 3.6", y2 - f(y/x)/x, [(x, Y)], [(2*x, Y), (x, 2*Y), (x, Y + x*Y)]),
    _ode("EqWorld 3.7", y2 - f(y/x)/x**3, [(x**2, x*Y)], [(2*x**2, x*Y), (x**2, 2*x*Y), (x, Y)]),
    _ode("EqWorld 3.8", y2 - f(y/sqrt(x))/x**Rational(3, 2), [(2*x, Y)], [(x, Y), (2*x, 2*Y + x*Y)]),
    _ode("EqWorld 3.9", y2 - x**(k - 2)*f(y/x**k), [(x/k, Y)], [(x, Y), (x/k, Y + x*Y)]),
    _ode("EqWorld 3.10", y2 - y*f(x**n*y**m)/x**2, [(-m*x/n, Y)], [(m*x/n, Y), (-m*x/n, 2*Y)]),
    _ode("EqWorld 3.11", y2 - f(y/sqrt(S))/S**Rational(3, 2), [(S, Y*(2*a*x + b)/2)], [(1, 0), (x, Y)]),
    _ode("EqWorld 3.12", y2 - f(y*exp(a*x))*exp(-a*x), [(-1/a, Y)], [(1/a, Y), (-1/a, 2*Y)]),
    _ode("EqWorld 3.13", y2 - y*f(y**m*exp(a*x)), [(-m/a, Y)], [(-1/a, Y), (-m/a, Y + x*Y)]),
    _ode("EqWorld 3.14", y2 - f(x**n*exp(a*y))/x**2, [(-a*x/n, 1)], [(-a*x, 1), (-a*x/n, 2)]),
    _ode("EqWorld 3.15", y2 - y*psi(x).diff(x, 2)/psi(x) - f(y/psi(x))/psi(x)**3,
         [(psi(x)**2, Y*psi(x)*psi(x).diff(x))], [(psi(x)**2, 2*Y*psi(x)*psi(x).diff(x)), (psi(x), Y*psi(x).diff(x))]),
    _ode("EqWorld 3.29", x*y2 - x**(n - 1)*f(x**n*y) + (n + 1)*y1, [(-x/(n*x**n), Y/x**n)],
         [(x/(n*x**n), Y/x**n), (-x/n, Y)]),
    _ode("EqWorld 3.31", y2 + a*y1 - f(y*exp(a*x))*exp(a*x), [(-exp(-a*x)/a, Y*exp(-a*x))],
         [(-1/a, Y), (exp(-a*x)/a, Y*exp(-a*x))]),
    _ode("EqWorld 3.32", x*y2 - y1*f(x**n*exp(a*y)), [(-a*x/n, 1)], [(a*x/n, 1), (-a*x/n, 1 + x*Y)]),
    _ode("EqWorld 3.33", x**2*y2 + x*y1 - f(x**n*exp(a*y)), [(-a*x/n, 1)], [(-a*x/n, 2), (-a/n, 1)]),
    _ode("EqWorld 3.48", y2 - f(x)*g(x*y1 - y), [(0, x)], [(0, x**2), (x, x), (0, Y)]),
    _ode("EqWorld 3.49", y2 - y*f(x*y1/y)/x**2, [(0, Y), (x, 0)], [(0, 1), (x**2, 0), (0, x*Y)]),
    _ode("EqWorld 3.50", g(x)*y2 + g(x).diff(x)*y1/2 - f(y)*h(y1*sqrt(g(x))), [(sqrt(g(x)), 0)], [(g(x), 0), (1, 0)]),
    Case("CRC 1, 10.11", [u.diff(t, 2) + u.diff(t) - diff(lam*(u + mu)**nu*u.diff(x), x)], [u],
         [(nu*x, 0, 2*(U + mu))], [(nu*x, 0, U + mu), (nu*x, 0, 2*U), (x, 0, 2*(U + mu))]),
]

# the same rejections in the systems and the symbolic powers of the catalogue
COUPLED = [
    Case("CRC 2, 17.9", [v.diff(t) + v*v.diff(x) - a*r.diff(x), r.diff(t) + diff(r*v, x)], [v, r],
         [(x, t, 0, 0), (0, -t, V, 2*R), (V**2/2 + a*R, V, 0, 0)],
         [(x, 2*t, 0, 0), (0, -t, V, R), (V**2 + a*R, V, 0, 0)]),
    Case("GeM (4.3)", [r.diff(t) + diff(r*v, x), r*(v.diff(t) + v*v.diff(x)) + p.diff(x),
                       p.diff(t) + v*p.diff(x) + 3*p*v.diff(x)], [r, p, v],
         [(x, t, 0, 0, 0), (0, 0, R, P, 0), (t*x, t**2, -R*t, -3*P*t, x - V*t)],
         [(x, 2*t, 0, 0, 0), (0, 0, R, 2*P, 0), (t*x, t**2, -R*t, -2*P*t, x - V*t)]),
]

POWERS = [
    _ode("Bluman-Kumei 3.3-4", 2*diff(lam*(y + k)**nu*y1, x) + x*y1, [(nu*x, 2*(Y + k))], [(nu*x, Y + k)]),
    _ode("Polyanin-Zaitsev 2.6.1.2", x*y2 + (n + m + 3)/(m + 1)*y1 - A*x**(n + 1)*y**m,
         [(x**((m - n - 1)/(m + 1)), -(n + 2)/(m + 1)*x**(-(n + 2)/(m + 1))*Y)],
         [(x, Y), (1, 0)]),
    _ode("Orhan (10)", diff(n*c*y**(n - 1)/m**2*y1, x) - c*y**n, [(sinh(2*m*x), m*cosh(2*m*x)*Y/n)],
         [(sinh(2*m*x), m*cosh(2*m*x)*Y)]),
    Case("EqWorld 1.4.2", [u.diff(x, 2) - v.diff(t) + k*u*(u**2 + v**2)**n, v.diff(x, 2) + u.diff(t) + k*v*(u**2 + v**2)**n],
         [u, v], [(x, 2*t, -U/n, -V/n), (0, 0, -V, U)], [(x, 2*t, -U, -V), (0, 0, V, U)]),
]

# arbitrary functions of several compound arguments, differentiated in the equation: their
# second derivatives occur in the condition
SEVERAL = [
    Case("k(u - x, t (u - x))", [u.diff(t) - diff(f(u - x, t*(u - x))*u.diff(x), x)], [u], [(1, 0, 1)],
         [(1, 0, 0), (0, 0, 1)]),
    Case("k(u - x, u_x)", [u.diff(t) - diff(f(u - x, u.diff(x)), x)], [u], [(1, 0, 1)], [(1, 0, 2), (1, 0, U)]),
    Case("k(u - x, t u_x), twice", [u.diff(t) - diff(f(u - x, t*u.diff(x)), x, 2)], [u], [(1, 0, 1)], [(1, 0, 0)]),
    Case("f(x + y, (x + y)**2)", [y2 - diff(f(x + y, (x + y)**2), x)], [y], [(1, -1)], [(1, 1), (1, 0)]),
    Case("f(y/x, x y')'", [x*diff(f(y/x, y1), x) - x*y2], [y], [(x, Y)], [(x, 2*Y), (2*x, Y)]),
]


def _check(cases: Sequence[Case]) -> None:
    for case in cases:
        jets = JetSpace(case.functions)
        q = len(case.functions)
        for expected, fields in [(True, case.generators), (False, case.perturbed)]:
            for field in fields:
                X = Symmetry(jets, field[:-q], field[-q:])
                assert check_symmetry(case.equations, case.functions, X) is expected, (case.name, field)


def _check_face(cases: Sequence[Case]) -> None:
    """The same on SymPy objects (one perturbed field per case)."""
    for case in cases:
        equations = [lie_sympy._sympy_expr(e) for e in case.equations]
        functions = [lie_sympy._sympy_function(e) for e in case.functions]
        jets = lie_sympy.JetSpace(functions)
        q = len(case.functions)
        for expected, fields in [(True, case.generators), (False, case.perturbed[:1])]:
            for field in fields:
                coefficients = [lie_sympy._sympy_expr(to_expr(e)) for e in field]
                X = lie_sympy.Symmetry(jets, coefficients[:-q], coefficients[-q:])
                assert lie_sympy.check_symmetry(equations, functions, X) is expected, (case.name, field)


def test_issue_76_published_generators() -> None:
    _check(ISSUE_76)


def test_issue_76_published_generators_on_sympy_objects() -> None:
    _check_face(ISSUE_76)


def test_coupled_systems() -> None:
    # the derivatives solved for occurred in the values of each other, and the scaling of the
    # equations of gas dynamics was rejected
    _check(COUPLED)
    _check_face(COUPLED)


def test_powers_with_symbolic_exponents() -> None:
    # (u + c)**(n + 1) and (u + c)**n were not related
    _check(POWERS)
    _check_face(POWERS)


def test_functions_of_several_compound_arguments() -> None:
    # f_12 was written in two ways, depending on the order of the derivatives
    _check(SEVERAL)


def test_sympy_derivatives_by_functions() -> None:
    # SymPy writes diff(k(u(x, t)), x) with Derivative(k(u(x, t)), u(x, t)): the conversion raised TypeError
    import sympy
    sx, st = sympy.symbols('x t')
    su = sympy.Function('u')(sx, st)
    sk = sympy.Function('k')
    jets = lie_sympy.JetSpace([su])
    flux = [sk(su)*su.diff(sx), sk(su, su.diff(sx)), sk(su.diff(sx))*su]
    for q in flux:
        equation = su.diff(st) - q.diff(sx)
        assert lie_sympy.check_symmetry(equation, su, lie_sympy.Symmetry(jets, [1, 0], [0]))
        assert not lie_sympy.check_symmetry(equation, su, lie_sympy.Symmetry(jets, [0, 0], [1]))


def test_leading_derivatives_of_a_coupled_system() -> None:
    # no value contains one of the derivatives solved for
    jets = JetSpace([v, r])
    eqs = [jets.to_jet(e) for e in [v.diff(t) + v*v.diff(x) - a*r.diff(x), r*(v.diff(x) + 1) + r.diff(t) + v*r.diff(x)]]
    values = leading_derivatives(jets, eqs)
    assert len(values) == 2
    for value in values.values():
        assert not value.free_symbols & set(values)
    for e in eqs:
        # the equations hold
        rest = e._xreplace_evaluated(dict(values.items()))
        assert isinstance(rest, Expr) and simplify(rest) == 0
    # h*(u_x + 1) is solved without u_x on the right
    (s, value), = leading_derivatives(jets, [eqs[1]]).items()
    assert s not in value.free_symbols
    # a consequence of the other equations is left out
    assert leading_derivatives(jets, [eqs[0], 2*eqs[0]]).keys() == leading_derivatives(jets, [eqs[0]]).keys()


def test_leading_derivative_inside_a_partial_derivative() -> None:
    # r_x is eliminated from f_1(r_x, v_x): it is the variable of a Derivative (TypeError before)
    jets = JetSpace([v, r])
    v_x, v_t, r_x, r_t = [jets.jet(i, J) for i in (0, 1) for J in ((1, 0), (0, 1))]
    values = leading_derivatives(jets, [r_x - x*V - r_t, v_t - Derivative(f(r_x, v_x), r_x)])
    assert values == {r_x: x*V + r_t, v_t: Subs(Derivative(f(xi, v_x), xi), xi, x*V + r_t)}


def test_scalings_of_a_system_are_found() -> None:
    found = {X.generator() for X in symmetries([v.diff(t) + v*v.diff(x) - a*r.diff(x), r.diff(t) + diff(r*v, x)],
                                               [v, r], degree=1)}
    assert found == {'d/dx', 'd/dt', 't*d/dx + d/dv', 'x*d/dx + v*d/dv + 2*r*d/dr', 't*d/dt - v*d/dv - 2*r*d/dr'}


def test_infinitesimal_condition_of_an_arbitrary_function() -> None:
    e = y2 - f(x + y, x*y)
    jets = JetSpace([y])
    assert infinitesimal_condition(y2 - f(x + y), y, Symmetry(jets, [1], [-1])) == [0]
    condition, = infinitesimal_condition(e, y, Symmetry(jets, [1], [-1]))
    # pr X(f(x + y, x y)) = (y - x) f_2
    assert expand(condition - (x - Y)*Subs(Derivative(f(x + Y, xi), xi), xi, x*Y)) == 0


def test_determining_system_with_an_arbitrary_function() -> None:
    # f(x + y, x y): the coefficients of the determining system are the two partial derivatives
    system, unknowns, variables = determining_system(y2 - f(x + y, x*y), y)
    xi0, eta0 = unknowns
    assert variables == [x, Y]
    # the remaining equation holds for no translation, and contains f_1 and f_2 once each
    partial_nodes = {d for e in system for d in e.atoms(Subs)}
    assert len(partial_nodes) == 2


def test_partials_of_undefined_functions() -> None:
    expressions: list[Expr] = [f(x + z, x*z), f(x*z, x*z), f(x + z, x), f(x, x), f(g(x*z), z), f(g(x + z, x), x - z)]
    for e in expressions:
        for first, second in [([x, z], [z, x]), ([x, x, z], [z, x, x]), ([x, z, z], [z, x, z])]:
            partials = UndefinedPartials()
            value, other = e, e
            for s1, s2 in zip(first, second):
                value, other = diff(value, s1), diff(other, s2)
            assert expand(partials.forward(value) - partials.forward(other)) == 0
            # back and forth
            back = partials.back(partials.forward(value))
            assert expand(partials.forward(back) - partials.forward(value)) == 0
    # a concrete function: f(a, b) = sin(a) b**2
    partials = UndefinedPartials()
    value = partials.back(partials.forward(diff(f(x + z, x*z), x, z)))
    q, s = x + z, x*z
    f11, f12, f22, f2 = -sin(q)*s**2, 2*cos(q)*s, 2*sin(q), 2*sin(q)*s
    nodes: dict[Basic, Basic] = {
        Subs(Derivative(f(xi, s), (xi, 2)), xi, q): f11, Subs(Derivative(f(xi, et), xi, et), (xi, et), (q, s)): f12,
        Subs(Derivative(f(q, et), (et, 2)), et, s): f22, Subs(Derivative(f(q, et), et), et, s): f2}
    assert all(node in value.atoms(Subs) for node in nodes)
    concrete = value._xreplace_evaluated(nodes)
    assert isinstance(concrete, Expr) and expand(concrete - diff(sin(q)*s**2, x, z)) == 0


def test_solutions_with_functions_of_several_compound_arguments() -> None:
    wave = u.diff(x, 2) - u.diff(t, 2)
    assert check_pde_solution(wave, u, f(x + t, (x + t)**2))
    assert not check_pde_solution(wave, u, f(x + t, (x - t)**2))
    euler = x**2*u.diff(x, 2) + 2*x*t*u.diff(x, t) + t**2*u.diff(t, 2)
    assert check_pde_solution(euler, u, f(x/t, t/x))
    assert not check_pde_solution(euler, u, f(x/t, t))
    # the chain rule of f(x**2, exp(x)) written out
    point = (x**2, exp(x))

    def partial(*variables: Symbol) -> Expr:
        return Subs(Derivative(f(xi, et), *variables), (xi, et), point)

    def chain(factor: int) -> Expr:
        return (factor*x**2*partial(xi, xi) + 4*x*exp(x)*partial(xi, et) + exp(2*x)*partial(et, et)
                + 2*partial(xi) + exp(x)*partial(et))
    assert check_ode_solution(y2 - chain(4), Eq(y, f(*point)), y) is True
    assert check_ode_solution(y2 - chain(3), Eq(y, f(*point)), y) is not True


def test_powers_are_related_only_where_they_are_equal() -> None:
    # exact: b**(m/2) is not sqrt(b**m)
    assert _vanishes((x + a)**(m + 1) - x*(x + a)**m - a*(x + a)**m)
    assert _vanishes(x**((m - 1)/(m + 1))*x**(2/(m + 1)) - x)
    assert _vanishes((x + a)**(m/2)*(x + a)**(m/3) - (x + a)**(5*m/6))
    assert not _vanishes(sqrt(x**m) - x**(m/2))
    assert not _vanishes(sqrt(x**(2*m)) - x**m)
    assert not _vanishes((x*z)**m - x**m*z**m)
    assert not _vanishes((x + a)**(m + 1) - x*(x + a)**m)
