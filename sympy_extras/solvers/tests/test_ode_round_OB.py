"""Tests of the ODE round, task OB: nonlinear equations of order two and
higher solved by reductions (:mod:`sympy_extras.solvers.nonlinear_ode`,
reached from :func:`~sympy_extras.solvers.ode.solve_ode`).

Every solution is checked by substitution, independently of the solver's
own check: an explicit solution is substituted into the equation, an
implicit relation ``G(x, y) = 0`` is differentiated implicitly, and the
residual is evaluated by SymPy and mpmath at random points with random
values of the constants. Before the round, each equation of the tests of
``solve_ode`` below had no solution, or an implicit one where an explicit
one exists (the probe of the round, ``probe_OB.py``).
"""
from __future__ import annotations

import random
import subprocess
import sys
import time

import mpmath
import sympy

from sympy_extras.core import Eq, Function, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cot, exp
from sympy_extras.interop import to_sympy
from sympy_extras.solvers.nonlinear_ode import (Scaling, dsolve_nonlinear, scaling_symmetry,
                                                total_antiderivative)
from sympy_extras.solvers.ode import solve_ode

x = Symbol('x')
y = Function('y')(x)
yp, ypp, yppp = y.diff(x), y.diff(x, 2), y.diff(x, 3)

_X = sympy.Symbol('x')
_Y = sympy.Function('y')(_X)
_T = sympy.Symbol('T_')


def _constants(e: sympy.Basic) -> list[sympy.Symbol]:
    return sorted((s for s in e.free_symbols if isinstance(s, sympy.Symbol) and s.name[:1] == 'C'
                   and s.name[1:].isdigit()), key=lambda s: s.name)


def _residuals(ode: Expr, solution: Eq, seed: int, real: bool = False) -> list[complex]:
    """The residual of ``ode`` at random points of the solution: ``x`` and
    the constants random rationals (with ``real``, only the points at
    which the solution is real are kept). An implicit relation
    ``G(x, y) = 0`` gives the derivatives of ``y`` by implicit
    differentiation (an integral in ``x`` differentiated to its integrand);
    its constant which occurs affinely drops out, the point ``(x, y)``
    being on the member of the family through it."""
    e = to_sympy(ode)
    s = to_sympy(solution)
    assert isinstance(e, sympy.Expr) and isinstance(s, sympy.Eq)
    n = max(d.derivative_count for d in e.atoms(sympy.Derivative))
    constants = _constants(s)
    parameters = [p for p in (e.free_symbols | s.free_symbols)
                  if isinstance(p, sympy.Symbol) and p not in constants and p != _X]
    rng = random.Random(seed)
    values: list[complex] = []
    if s.lhs == _Y and not s.rhs.has(_Y):
        residual = e.subs(_Y, s.rhs).doit()
        for _ in range(12):
            point: dict[sympy.Basic, sympy.Basic] = {
                c: sympy.Rational(rng.randint(1, 9), rng.randint(2, 5))*rng.choice([1, -1]) for c in constants}
            point.update({p: sympy.Rational(rng.randint(3, 9), 2) for p in parameters})
            point[_X] = sympy.Rational(rng.randint(3, 17), 10)
            if real:
                value = complex(sympy.N(s.rhs.subs(point), 20))
                if abs(value.imag) > 1e-12:
                    continue
            with mpmath.workdps(30):
                values.append(complex(sympy.N(residual.subs(point), 25)))
        return values
    G = s.lhs - s.rhs
    # y' from dG/dx = 0, linear in y' (the derivative of an integral in x
    # is its integrand)
    P = sympy.Symbol('P_')
    D1 = sympy.diff(G, _X).subs(sympy.Derivative(_Y, _X), P).subs(_Y, _T)
    assert not D1.has(sympy.Derivative, sympy.Integral, _Y), solution
    assert sympy.simplify(sympy.diff(D1, P, 2)) == 0, solution
    derivatives = [_T, -D1.subs(P, 0)/sympy.diff(D1, P)]
    for _ in range(2, n + 1):
        derivatives.append(sympy.diff(derivatives[-1], _X) + sympy.diff(derivatives[-1], _T)*derivatives[1])
    residual = e
    for k in range(n, 0, -1):
        residual = residual.subs(sympy.Derivative(_Y, (_X, k)), derivatives[k])
    residual = residual.subs(_Y, _T)
    affine = [c for c in constants if not sympy.diff(G, c).has(_X, _Y, *constants)]
    assert affine, solution
    for _ in range(12):
        point = {c: sympy.Rational(rng.randint(1, 9), rng.randint(2, 5))*rng.choice([1, -1]) for c in constants}
        point[affine[-1]] = sympy.Rational(1, 3)
        point.update({p: sympy.Rational(rng.randint(3, 9), 2) for p in parameters})
        point[_X] = sympy.Rational(rng.randint(3, 17), 10)
        point[_T] = sympy.Rational(rng.randint(3, 17), 10)*rng.choice([1, -1])
        with mpmath.workdps(30):
            values.append(complex(sympy.N(residual.subs(point), 25)))
    return values


def _solves(ode: Expr, solution: Eq, seed: int = 1) -> bool:
    values = [v for v in _residuals(ode, solution, seed) if v == v and abs(v) != float('inf')]
    return len(values) >= 4 and all(abs(v) < 1e-12 for v in values)


def _explicit(solution: Eq) -> bool:
    return solution.lhs == y and isinstance(solution.rhs, Expr) and not solution.rhs.has(y)


def _number_of_constants(solution: Eq) -> int:
    return len(_constants(to_sympy(solution)))


def test_total_antiderivative() -> None:
    # (y**2)'' = 2: y y'' + y'^2 - 1 is the derivative of y y' - x
    G = total_antiderivative(y*ypp + yp**2 - 1, y)
    assert G is not None and (G.diff(x) - (y*ypp + yp**2 - 1)).expand() == 0
    # of order three: (y**2/2)''' = y y''' + 3 y' y''
    G = total_antiderivative(y*yppp + 3*yp*ypp, y)
    assert G is not None and (G.diff(x) - (y*yppp + 3*yp*ypp)).expand() == 0
    # not exact (an integrating factor 1/y**2 is needed)
    assert total_antiderivative(y*ypp - yp**2, y) is None
    assert total_antiderivative(ypp - 6*y**2 - x, y) is None


def test_scaling_symmetry() -> None:
    # x -> c x, y -> y/sqrt(c) (Lane-Emden, index 5)
    assert scaling_symmetry(ypp + 2*yp/x + y**5, y) == Scaling('power', Rational(-1, 2))
    # x -> c x, y -> y - 2 log(c) (Liouville-Bratu-Gelfand in the plane)
    assert scaling_symmetry(ypp + yp/x + exp(y), y) == Scaling('log', Integer(-2))
    # y -> c y only
    assert scaling_symmetry(y*ypp - yp**2 - x*y**2, y) == Scaling('dependent', Integer(1))
    # Painleve I has none
    assert scaling_symmetry(ypp - 6*y**2 - x, y) is None


def test_exact_second_order() -> None:
    # y y'' + y'^2 = 1 is (y**2)'' = 2: y**2 = x**2 + C1 x + C2 (no solution before)
    ode = y*ypp + yp**2 - 1
    found = solve_ode(ode, y)
    assert len(found) == 2 and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 2 for s in found)


def test_missing_dependent_variable() -> None:
    # y'' = y'^2 + 1: y' = tan(x + C1), y = C2 - log(cos(x + C1)) (no solution before)
    ode = ypp - yp**2 - 1
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 2 for s in found)
    # of order three: y''' = y''**2 (no solution before)
    ode = yppp - ypp**2
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 3 for s in found)


def test_autonomous_explicit() -> None:
    # y'' = y y': y' = y**2/2 + C1, a tangent; the solution was an implicit
    # Piecewise of logarithms in sqrt(1/C1)
    ode = ypp - y*yp
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 2 for s in found)
    # y y'' = y'^2 + 1, the catenary y = cosh(C1 (x + C2))/C1 (no solution before)
    ode = y*ypp - yp**2 - 1
    found = solve_ode(ode, y)
    assert found and all(_solves(ode, s) and _number_of_constants(s) == 2 for s in found)
    assert any(_explicit(s) for s in found)


def test_autonomous_implicit_quadrature() -> None:
    # y'' = -1/y**2 (Newton): x = C2 + an elementary quadrature; it took
    # 117 seconds before, the relation in a Piecewise
    ode = ypp + 1/y**2
    start = time.time()
    found = solve_ode(ode, y)
    assert time.time() - start < 90
    assert found and all(_solves(ode, s) and _number_of_constants(s) == 2 for s in found)
    # y'' = 2 y**3: an elliptic quadrature, left as an integral (the solver
    # ran for more than 400 seconds before)
    ode = ypp - 2*y**3
    found = solve_ode(ode, y)
    assert found and all(_solves(ode, s) and _number_of_constants(s) == 2 for s in found)


def test_exact_third_order() -> None:
    # y y''' + 3 y' y'' = (y**2/2)''' (no solution before)
    ode = y*yppp + 3*yp*ypp
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 3 for s in found)


def test_linear_first_integral_first() -> None:
    # y y''' = y' y'' has the first integrals y y'' - y'^2 = C1 (multiplier
    # 1) and y''/y = C1 (multiplier 1/y**2); the linear one gives the
    # exponentials (no solution before, then an implicit integral)
    ode = y*yppp - yp*ypp
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 3 for s in found)


def test_no_spurious_branch() -> None:
    # y'' = (1 + y'^2)**(3/2), circles: the inversion of y'/sqrt(1 + y'^2) = x
    # + C1 by squaring gave the wrong branch -X/sqrt(1 - X**2) as well, a
    # solution off the real line only; every solution returned must solve
    # the equation at the real points where it is real (no solution before)
    ode = ypp - (1 + yp**2)**Rational(3, 2)
    found = solve_ode(ode, y)
    assert found
    for s in found:
        assert _explicit(s)
        values = _residuals(ode, s, 3, real=True)
        assert values and all(abs(v) < 1e-12 for v in values), s


def test_scaling_reductions() -> None:
    # x**2 y'' + x y' + x y y' = 0 is equidimensional: y'' + y y' = 0 in log(x)
    # (an implicit Piecewise before)
    ode = x**2*ypp + x*yp + x*y*yp
    found = solve_ode(ode, y)
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 2 for s in found)
    # Lane-Emden of index 5: the two-parameter family of the scaling
    # reduction, an elliptic quadrature (no solution before)
    ode = ypp + 2*yp/x + y**5
    found = solve_ode(ode, y)
    assert found and all(_solves(ode, s) and _number_of_constants(s) == 2 for s in found)


def test_inversion() -> None:
    # y'' = y**2/x**5 (Emden-Fowler, n + m + 3 = 0): x = 1/t, y = u/t gives
    # u'' = u**2, an elliptic quadrature (no solution in 400 seconds before)
    ode = ypp - y**2/x**5
    start = time.time()
    found = solve_ode(ode, y)
    assert time.time() - start < 150
    assert found and all(_solves(ode, s) and _number_of_constants(s) == 2 for s in found)


def test_logarithmic_first_integral() -> None:
    # y'' + cot(y) y'^2 + y'/x = 0 (Liouville): the first integral log(x) +
    # log(sin(y)) + log(y') = C1 is x sin(y) y' = C1, separable. A guard,
    # not a fix (the point symmetries solved it before the round): the
    # first version of the reductions took 135 seconds on it, its first
    # integral left in logarithms and the check of the solutions of the
    # scaling reduction not concluding (cot(acos(z)) is not evaluated)
    ode = ypp + cot(y)*yp**2 + yp/x
    start = time.time()
    found = solve_ode(ode, y)
    assert time.time() - start < 60
    assert found and all(_explicit(s) and _solves(ode, s) and _number_of_constants(s) == 2 for s in found)


def test_painleve_refused() -> None:
    # no closed form: no solution, and no hang
    start = time.time()
    assert solve_ode(ypp - 6*y**2 - x, y) == []
    assert time.time() - start < 120


def test_dsolve_nonlinear() -> None:
    found = dsolve_nonlinear(ypp - yp**2 - 1, y)
    assert found and all(_explicit(s) and _solves(ypp - yp**2 - 1, s) for s in found)
    # a linear equation is not reduced here
    assert dsolve_nonlinear(ypp + y, y) == []
    # a parameter: the reductions see it as a symbol
    k = Symbol('k')
    ode = ypp - k*yp**2
    found = dsolve_nonlinear(ode, y)
    assert found and all(_solves(ode, s) for s in found)


_NATIVE = r'''
import sys
from sympy_extras.core import Function, Symbol
from sympy_extras.solvers.nonlinear_ode import dsolve_nonlinear
from sympy_extras.solvers.ode import solve_ode
x = Symbol('x')
y = Function('y')(x)
assert str(dsolve_nonlinear(y.diff(x, 2) - y.diff(x)**2 - 1, y)) == '[Eq(y(x), C2 - log(cos(C1 + x)))]'
assert len(solve_ode(y*y.diff(x, 2) + y.diff(x)**2 - 1, y)) == 2
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_reductions_do_not_load_sympy() -> None:
    # the module is native: the reductions, their quadratures and
    # inversions run without SymPy
    out = subprocess.run([sys.executable, '-c', _NATIVE], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == 'FREE', out.stdout
