from __future__ import annotations

import sympy
from sympy import Function, symbols, exp, sqrt, erf, simplify
from sympy.solvers.pde import checkpdesol
from sympy.testing.pytest import raises

from sympy_extras.solvers.pde_sympy import pde_symmetries, similarity_reduction, pdsolve_lie
from sympy_extras.solvers.lie_sympy import check_symmetry, JetSpace, Symmetry

x, t = symbols('x t')
u = Function('u')(x, t)
heat = u.diff(t) - u.diff(x, 2)
burgers = u.diff(t) + u*u.diff(x) - u.diff(x, 2)


def test_pde_symmetries() -> None:
    syms = pde_symmetries(heat, u, degree=3)
    assert len(syms) == 6
    assert [s.generator() for s in syms][:3] == ['u*d/du', 'd/dt', 'd/dx']
    assert all(check_symmetry(heat, u, s) for s in syms)
    assert len(pde_symmetries(heat, u, degree=3, superposition=True)) > 6


def test_similarity_reduction_heat() -> None:
    jets = JetSpace([u])
    usym = jets.u[0]
    scaling = Symmetry(jets, [x, 2*t], [0])
    r = similarity_reduction(heat, u, scaling)
    assert r.z == x/sqrt(t)
    assert r.solution == r.F.func(x/sqrt(t))
    F, z = r.F, r.variable
    assert simplify(r.ode/(z*F.diff(z) + 2*F.diff(z, 2))).is_number
    galilean = Symmetry(jets, [2*t, 0], [-x*usym])
    r = similarity_reduction(heat, u, galilean)
    assert r.z == t
    assert simplify(r.solution/(r.F.func(t)*exp(-x**2/(4*t)))) == 1
    # translation in time: stationary solutions
    r = similarity_reduction(heat, u, Symmetry(jets, [0, 1], [0]))
    assert r.z == x and r.ode == r.F.diff(r.variable, 2)
    # no similarity variable without a motion of the independent variables
    raises(NotImplementedError, lambda: similarity_reduction(heat, u, Symmetry(jets, [0, 0], [usym])))
    raises(NotImplementedError, lambda: similarity_reduction(heat, u, Symmetry(jets, [usym, 0], [0])))


def test_pdsolve_lie_heat() -> None:
    sols = pdsolve_lie(heat, u, degree=3)
    rhs = [s.rhs for s in sols]
    C1, C2 = symbols('C1 C2')
    assert C1 + C2*erf(x/(2*sqrt(t))) in rhs
    assert C1*exp(-x**2/(4*t))/sqrt(t) in rhs
    for s in sols:
        assert checkpdesol(heat, s, u)[0]


def test_pdsolve_lie_burgers_and_traveling_waves() -> None:
    sols = pdsolve_lie(burgers, u)
    assert sols
    for s in sols:
        assert checkpdesol(burgers, s, u)[0]
    # a traveling wave from the sum of the two translations
    jets = JetSpace([u])
    c = symbols('c', positive=True)
    wave = Symmetry(jets, [c, 1], [0])
    r = similarity_reduction(burgers, u, wave)
    assert r.z == x - c*t
    assert r.ode.has(r.F.diff(r.variable, 2))


def test_first_order_equations_give_an_arbitrary_function() -> None:
    # the bug: the invariant of a symmetry along the characteristics
    # reduces a first order linear equation to the equation 0 = 0, and
    # pdsolve_lie raised an IndexError; every F(z) is a solution there
    c = symbols('c')
    for pde in (u.diff(t) + x*u.diff(x), u + 2*u.diff(t) - 2*u.diff(x), 3*t*u.diff(t) + x*u.diff(x),
                u.diff(t) - t*u.diff(x), t*u.diff(t) + x*u.diff(x) + u):
        sols = pdsolve_lie(pde, u)
        general = [s for s in sols if any(f.func.__name__ == 'F' for f in s.rhs.atoms(sympy.Function))]
        assert general, pde
        for s in sols:
            assert checkpdesol(pde, s, u)[0], (pde, s)
            # a concrete function in place of F
            concrete = s.rhs.replace(lambda e: isinstance(e, sympy.Function) and e.func.__name__ == 'F',
                                     lambda e: sympy.sin(e.args[0]) + c*e.args[0]**2)
            assert simplify(pde.subs(u, concrete).doit()) == 0, (pde, s)


def test_invariant_solutions_hold_on_both_sides() -> None:
    # the bug: the first root of z = t**2/2 - x**2/8 for t, -sqrt(x**2 +
    # 8*z)/2, is -sqrt(t**2) and not t: the invariant solution held for
    # t < 0 only, and the reduced equation, its leading coefficient zero on
    # that root, was F + zoo*F' (with check=False the wrong solution was
    # returned)
    pde = u - u.diff(t) + 2*u.diff(x)
    jets = JetSpace([u])
    usym = jets.u[0]
    symmetry = Symmetry(jets, [t, x/4], [usym*x/4])
    try:
        r = similarity_reduction(pde, u, symmetry)
        assert not r.ode.has(sympy.zoo, sympy.nan)
    except NotImplementedError:
        pass
    for s in pdsolve_lie(pde, u, [symmetry], check=False):
        residual = pde.subs(u, s.rhs).doit()
        for point in ({x: sympy.Rational(3, 2), t: sympy.Rational(7, 5)}, {x: 1, t: -2}):
            values = {c: 1 for c in s.rhs.free_symbols - {x, t}}
            assert abs(sympy.N(residual.subs(point).subs(values), 30)) < 1e-20, s
