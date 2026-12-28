"""Regression tests of the ODE round, task OA (first order equations):
implicit solutions made explicit where every branch is valid, Bernoulli's
equation with a fractional power as a relation, Riccati equations rational
in a new variable, the homogeneous equation with a root at negative ``x``,
and the equations of higher degree in ``y'`` (Clairaut, d'Alembert,
solvable for ``y`` or ``x``, singular solutions).

Every solution is checked by substitution here, independently of the
solver's own checks: an explicit ``y = g`` at real points with real values
of the constants (of both signs; the points where ``g`` is not real are
skipped), an implicit ``R(x, y) = C1`` at real points ``(x, y)`` with
``y'`` from implicit differentiation."""
from __future__ import annotations

import random
import subprocess
import sys
from typing import Optional

import pytest

from sympy_extras.core import Dummy, Eq, Function, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import evalf, to_complex
from sympy_extras.core.expr import Expr
from sympy_extras.functions import LambertW, atan, cos, exp, log, sin, sqrt, tan
from sympy_extras.solvers.first_order import (_derivative_polynomial, _replaced, bernoulli_relation, clairaut_ode,
    dalembert_ode, riccati_by_substitution, singular_solutions, solvable_for_x_ode, solvable_for_y_ode)
from sympy_extras.solvers.implicit_forms import explicit_branches, explicit_forms, holds_wherever_real, real_verdict
from sympy_extras.solvers.ode import solve_ode

x, C1 = Symbol('x'), Symbol('C1')
y = Function('y')(x)
yp = y.diff(x)


def _value(e: Expr, values: dict[Symbol, Expr]) -> Optional[complex]:
    try:
        value = evalf(e, 30, subs=values)
    except (ValueError, TypeError, ZeroDivisionError, ArithmeticError):
        return None
    if value.free_symbols:
        return None
    try:
        return to_complex(value)
    except (ValueError, TypeError):
        return None


def _real(z: Optional[complex]) -> bool:
    return z is not None and abs(z.imag) <= 1e-20*max(1.0, abs(z.real))


def _point(rng: random.Random, names: list[Symbol]) -> dict[Symbol, Expr]:
    return {s: Rational(rng.choice([-1, 1])*rng.randint(1, 40), rng.randint(1, 12)) for s in names}


def _explicit(equation: Expr, solution: Basic, wanted: int = 4) -> bool:
    """``y = g`` solves ``equation`` at ``wanted`` real points (the points
    where ``g`` is complex or undefined skipped; at most 200 tried)."""
    assert isinstance(solution, Eq) and solution.lhs == y
    g = solution.rhs
    assert isinstance(g, Expr)
    residual = _replaced(equation, {yp: g.diff(x)})
    residual = _replaced(residual, {y: g})
    names = sorted((s for s in residual.free_symbols | g.free_symbols if isinstance(s, Symbol)), key=str)
    rng = random.Random(str(g))
    checked = 0
    for _ in range(200):
        point = _point(rng, names)
        value = _value(g, point)
        if not _real(value):
            continue
        r = _value(residual, point)
        if r is None:
            continue
        assert value is not None
        if abs(r) > 1e-15*max(1.0, abs(value)):
            return False
        checked += 1
        if checked >= wanted:
            return True
    return False


def _implicit(equation: Expr, solution: Basic, wanted: int = 4) -> bool:
    """``R(x, y) = C1`` (``C1`` on the right only) solves ``equation``:
    ``F(x, y, -R_x/R_y) = 0`` at ``wanted`` real points ``(x, y)`` where
    ``R`` is real."""
    assert isinstance(solution, Eq) and solution.rhs == C1 and isinstance(solution.lhs, Expr)
    assert not solution.lhs.has(C1)
    F, _, u, p = _derivative_polynomial(equation, y)
    Y = Dummy('Y')
    R = _replaced(solution.lhs, {y: Y})
    slope = -R.diff(x)/R.diff(Y)
    total = _replaced(_replaced(F, {p: slope}), {u: Y})
    rng = random.Random(str(R))
    checked = 0
    for _ in range(200):
        point = _point(rng, [x])
        point[Y] = Rational(rng.choice([-1, 1])*rng.randint(1, 40), rng.randint(1, 12))
        if not _real(_value(R, point)):
            continue
        r = _value(total, point)
        if r is None:
            continue
        if abs(r) > 1e-15:
            return False
        checked += 1
        if checked >= wanted:
            return True
    return False


def _found(equation: Expr) -> list[Eq]:
    solutions = solve_ode(equation, y)
    assert isinstance(solutions, list)
    return [s for s in solutions if isinstance(s, Eq)]


def _explicit_values(solutions: list[Eq]) -> list[Basic]:
    return [s.rhs for s in solutions if s.lhs == y]


# implicit relations made explicit


def test_tan_relation_made_explicit() -> None:
    # was Eq(tan(y(x)), C1 + x)
    equation = yp - cos(y)**2
    solutions = _found(equation)
    assert solutions == [Eq(y, atan(C1 + x))]
    assert _explicit(equation, solutions[0])


def test_atan_relations_made_explicit() -> None:
    # were Eq(atan(y(x)), C1 + x) and Eq(atan(y(x)), C1 + atan(x))
    equation = yp - 1 - y**2
    solutions = _found(equation)
    assert solutions == [Eq(y, tan(C1 + x))]
    assert _explicit(equation, solutions[0])
    equation = (1 + x**2)*yp - (1 + y**2)
    solutions = _found(equation)
    assert len(solutions) == 1 and solutions[0].lhs == y
    assert _explicit(equation, solutions[0])


def test_lambert_relation_made_explicit_on_both_branches() -> None:
    # was Eq(log(y(x)) + y(x), C1 + log(x))
    equation = yp - y/(x*(1 + y))
    solutions = _found(equation)
    assert _explicit_values(solutions) == [LambertW(C1*x), LambertW(C1*x, -1)]
    assert all(_explicit(equation, s) for s in solutions)


def test_riccati_relation_made_explicit() -> None:
    # was an implicit relation in atan(y(x)*exp(-x))
    equation = yp - exp(-x)*y**2 - y - exp(x)
    solutions = _found(equation)
    assert solutions == [Eq(y, exp(x)*tan(C1 + x))]
    assert _explicit(equation, solutions[0])


def test_arcsine_relation_stays_implicit() -> None:
    # decision: sin(C1 + x) solves y' = sqrt(1 - y**2) only where cos(C1 + x) >= 0
    equation = yp - sqrt(1 - y**2)
    assert not holds_wherever_real(equation, y, sin(C1 + x))
    solutions = _found(equation)
    assert all(not (s.lhs == y and s.rhs.has(C1)) for s in solutions)
    assert explicit_forms(equation, [s for s in solutions if s.lhs != y], y) == [s for s in solutions if s.lhs != y]


def test_explicit_branches_need_every_branch() -> None:
    lambert = explicit_branches(y + log(y) - C1 - log(x), yp - y/(x*(1 + y)), y)
    assert lambert == [LambertW(C1*x), LambertW(C1*x, -1)]
    from sympy_extras.functions import asin
    assert explicit_branches(asin(y) - C1 - x, yp - sqrt(1 - y**2), y) is None


# Bernoulli, Riccati in a new variable, the homogeneous equation at x < 0


def test_bernoulli_with_a_root_as_a_relation() -> None:
    # was []: y = v**2 solves the equation only where v >= 0
    equation = yp + y - x*sqrt(y)
    relation = bernoulli_relation(equation, y)
    assert relation == Eq(sqrt(y), C1*exp(-x/2) + x - 2)
    assert _found(equation) == [relation]
    # the relation: y = v**2 with v = sqrt(y) >= 0, v' = (x - v)/2
    v = C1*exp(-x/2) + x - 2
    assert (v.diff(x) - (x - v)/2).expand() == 0


def test_riccati_rational_in_cos() -> None:
    # was []: dy/dt = y**2 - 2/t**2 in t = cos(x)
    equation = yp + y**2*sin(x) - 2*sin(x)/cos(x)**2
    solution = riccati_by_substitution(equation, y)
    assert solution is not None and _explicit(equation, solution)
    solutions = _found(equation)
    assert len(solutions) == 1 and solutions[0].rhs.has(C1) and _explicit(equation, solutions[0])


def test_riccati_rational_in_log() -> None:
    equation = yp - y**2/x - log(x)**2/x
    solution = riccati_by_substitution(equation, y)
    assert solution is not None and isinstance(solution, Eq) and solution.rhs.has(C1)
    assert _explicit(equation, solution)


def test_homogeneous_root_at_negative_x() -> None:
    # was wrong at x < 0: log(x) of a negative x in the homogeneous substitution
    equation = x*yp - y - sqrt(x**2 + y**2)
    solutions = _found(equation)
    assert len(solutions) == 1
    g = solutions[0].rhs
    assert isinstance(g, Expr)
    residual = _replaced(_replaced(equation, {yp: g.diff(x)}), {y: g})
    for x0 in (Rational(-3, 2), Rational(-7, 10), Rational(3, 2)):
        for c in (Rational(1, 3), Rational(-2, 1)):
            r = _value(residual, {x: x0, C1: c})
            assert r is not None and abs(r) < 1e-20


# equations of higher degree in y'


def test_clairaut_singular_solutions() -> None:
    # were the lines only
    equation = y - x*yp - yp**2
    assert _found(equation) == [Eq(y, C1**2 + C1*x), Eq(y, -x**2/4)]
    equation = y - x*yp - 1/yp
    solutions = _found(equation)
    assert _explicit_values(solutions)[1:] == [-2*sqrt(x), 2*sqrt(x)]
    assert all(_explicit(equation, s) for s in solutions)
    equation = y - x*yp - sqrt(1 + yp**2)
    found = clairaut_ode(equation, y)
    assert found is not None and _explicit_values(found) == [C1*x + sqrt(C1**2 + 1), sqrt(1 - x**2)]
    assert all(_explicit(equation, s) for s in found)


def test_dalembert_relations_and_lines() -> None:
    # was []: y = x*p**2 + p
    equation = y - x*yp**2 - yp
    solutions = dalembert_ode(equation, y)
    assert solutions is not None
    relations = [s for s in solutions if s.lhs != y]
    assert len(relations) == 2 and all(_implicit(equation, s) for s in relations)
    assert sorted(map(str, _explicit_values(solutions))) == ['0', 'x + 1']
    assert all(_explicit(equation, s) for s in solutions if s.lhs == y)
    assert _found(equation) == solutions


def test_dalembert_cubic_relations_stay_implicit() -> None:
    # y = 2*x*p + p**2: the relations are cubic in a root of y
    equation = y - 2*x*yp - yp**2
    solutions = _found(equation)
    relations = [s for s in solutions if s.lhs != y]
    assert len(relations) == 2 and all(_implicit(equation, s) for s in relations)
    assert _explicit_values(solutions) == [0]


def test_singular_solutions_of_quadratic_equations() -> None:
    # were the general solutions only
    equation = yp**2 - 4*y
    assert _found(equation) == [Eq(y, (C1 + 2*x)**2/4), Eq(y, 0)]
    equation = yp**2 + y**2 - 1
    solutions = _found(equation)
    assert sorted(map(str, _explicit_values(solutions)[1:])) == ['-1', '1']
    assert all(_explicit(equation, s) for s in solutions)
    equation = x*yp**2 - 2*y*yp + x
    solutions = _found(equation)
    assert _explicit_values(solutions) == [(C1**2 + x**2)/(2*C1), -x, x]
    assert all(_explicit(equation, s) for s in solutions)
    assert sorted(map(str, singular_solutions(equation, y, solutions[:1]))) == ['Eq(y(x), -x)', 'Eq(y(x), x)']


def test_cubic_in_the_derivative() -> None:
    # Kamke 1.564-like: p**3 - 4*x*y*p + 8*y**2 = 0, with y = 0 and y = 4*x**3/27
    equation = yp**3 - 4*x*y*yp + 8*y**2
    solutions = _found(equation)
    assert _explicit_values(solutions)[1:] == [0, 4*x**3/27]
    assert all(_explicit(equation, s) for s in solutions)


def test_solvable_for_y() -> None:
    # was []: y = p*sin(p) + cos(p), p = asin-branches of x + C1
    equation = y - yp*sin(yp) - cos(yp)
    found = solvable_for_y_ode(equation, y)
    assert found is not None and len(found) == 2
    assert all(_explicit(equation, s) for s in found)
    equation = y - yp**2 - yp**3
    solutions = _found(equation)
    assert len(solutions) == 3 and _explicit_values(solutions)[2] == 0
    assert all(_explicit(equation, s) for s in solutions)


def test_solvable_for_x() -> None:
    # was []: x = y/p + p
    equation = x - y/yp - yp
    solutions = solvable_for_x_ode(equation, y)
    assert solutions is not None
    assert _found(equation) == [Eq(y, -C1**2 + C1*x), Eq(y, x**2/4)]
    assert all(_explicit(equation, s) for s in _found(equation))


def test_the_helpers_refute_wrong_solutions() -> None:
    assert not _explicit(yp - cos(y)**2, Eq(y, tan(C1 + x)))
    assert not _implicit(y - x*yp**2 - yp, Eq(y - x, C1))


# follow-up after the merge of the ODE round


def _at_points(equation: Expr, solution: Eq, points: list[tuple[Rational, Rational]]) -> int:
    """How many of the ``points`` ``(x, C1)`` make the explicit ``solution``
    real; it must solve ``equation`` at each of them."""
    g = solution.rhs
    assert solution.lhs == y and isinstance(g, Expr)
    residual = _replaced(_replaced(equation, {yp: g.diff(x)}), {y: g})
    real = 0
    for x0, c0 in points:
        value = _value(g, {x: x0, C1: c0})
        if not _real(value):
            continue
        r = _value(residual, {x: x0, C1: c0})
        assert value is not None and r is not None and abs(r) < 1e-15*max(1.0, abs(value)), (solution, x0, c0)
        real += 1
    return real


def test_both_real_lambert_branches_of_a_homogeneous_equation() -> None:
    # sympy/sympy#31275 V246: only the principal branch was returned, as the
    # branch -1 (real for -1/e**2 <= C1*x < 0) was real at two sample points only
    equation = y + (x*log(y/x) - 2*x)*yp
    solutions = _found(equation)
    assert len(solutions) == 2 and solutions[1].has(LambertW) and solutions[1] != solutions[0]
    assert all(isinstance(s.rhs, Expr) and not s.rhs.has(exp(C1)) for s in solutions)
    points = [(Rational(1, 2), Rational(-1, 5)), (Rational(2), Rational(-1, 20)), (Rational(-1), Rational(1, 10)),
              (Rational(3), Rational(-1, 30)), (Rational(1, 3), Rational(2)), (Rational(-2), Rational(-1, 7))]
    assert all(_at_points(equation, s, points) >= 3 for s in solutions)


def test_unchecked_lower_branch_keeps_the_relation(monkeypatch: pytest.MonkeyPatch) -> None:
    # the branch -1 could not be checked (no real sample point): the
    # principal branch alone is not returned, the relation stays
    import sympy_extras.solvers.implicit_forms as implicit_forms
    relation = y + log(y) - C1 - log(x)
    equation = yp - y/(x*(1 + y))
    assert explicit_branches(relation, equation, y) == [LambertW(C1*x), LambertW(C1*x, -1)]
    monkeypatch.setattr(implicit_forms, '_LOWER_SAMPLES', 0)
    assert explicit_branches(relation, equation, y) is None
    assert real_verdict(equation, y, LambertW(x - 1000, -1)) is None
    assert real_verdict(equation, y, LambertW(C1*x, -1)) is True
    assert real_verdict(equation, y, LambertW(C1*x, -1) + 1) is False


def test_orbits_of_planar_systems_stay_first_integrals() -> None:
    # the Lotka-Volterra orbit x - log(x) + y - log(y) = C1 became two
    # LambertW families with a quadrature once orbits were made explicit
    from sympy_extras.solvers.ode_systems import solve_ode_system
    t = Symbol('t')
    u, v = Function('x')(t), Function('y')(t)
    families = solve_ode_system([Eq(u.diff(t), u - u*v), Eq(v.diff(t), -v + u*v)], [u, v])
    assert families == [[Eq(u + v - log(u) - log(v), C1)]]
    # solve_ode keeps a relation on request
    assert solve_ode(yp - cos(y)**2, y, explicit=False) == [Eq(tan(y), C1 + x)]


_NATIVE_IMPLICIT_FORMS = r'''
import sys
from sympy_extras.core import Eq, Function, Symbol
from sympy_extras.functions import cos, tan, sqrt
from sympy_extras.solvers.implicit_forms import explicit_forms
from sympy_extras.solvers.first_order import singular_solutions
x, C1 = Symbol('x'), Symbol('C1')
y = Function('y')(x)
assert str(explicit_forms(y.diff(x) - cos(y)**2, [Eq(tan(y), C1 + x)], y)) == '[Eq(y(x), atan(C1 + x))]'
assert str(singular_solutions(y.diff(x)**2 - 4*y, y, [Eq(y, (C1 + x)**2)])) == '[Eq(y(x), 0)]'
print('SYMPY' if 'sympy' in sys.modules else 'FREE')
'''


def test_native_implicit_forms_do_not_load_sympy() -> None:
    """The inversion of implicit solutions and the singular solutions load
    no SymPy."""
    out = subprocess.run([sys.executable, '-c', _NATIVE_IMPLICIT_FORMS], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == 'FREE', out.stdout
