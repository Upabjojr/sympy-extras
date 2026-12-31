"""Initial and boundary value problems: task IVP of the solvers round.

Each test failed on master c4582f74 (a wrong answer, an answer lost, a
refusal or an error) and passes after the change. The answers are
checked against solutions derived by hand, by substitution into the
equation and the conditions, numerically at random points.
"""
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import Eq, Function, Rational, Symbol
from sympy_extras.core.expr import Expr, ExprLike
from sympy_extras.functions import tan, tanh
from sympy_extras.solvers.ode import solve_ode
from sympy.testing.pytest import raises

x = Symbol('x')
f = Function('y')
y = f(x)


def d(n: int, point: ExprLike) -> Expr:
    """The key of the condition on the ``n``-th derivative at ``point``."""
    return y.diff(x, n).subs(x, point)


def _value(e: Expr) -> Optional[complex]:
    return reliable_complex(e, 30)


def _same(a: Expr, b: Expr, points: tuple[Rational, ...] = (Rational(1, 3), Rational(-2, 5), Rational(3, 7))
          ) -> bool:
    """Whether ``a`` and ``b`` agree at the points (numerically)."""
    for p in points:
        v = _value((a - b).subs(x, p))
        if v is None or abs(v) > 1e-20:
            return False
    return True


def _rhs(solutions: list[Eq]) -> list[Expr]:
    out: list[Expr] = []
    for s in solutions:
        assert s.lhs == y
        rhs = s.rhs
        assert isinstance(rhs, Expr)
        out.append(rhs)
    return out


# ---------------------------------------------------------------------------
# solutions lost: the equations of the constants not solved, [] taken for a proof

def test_coth_family_at_a_pole() -> None:
    # y' = y**2 - 1 has the family 1/tanh(C1 - x): y(0) = 0 needs tanh(C1) infinite, C1 = I*pi/2; [] before
    found = _rhs(solve_ode(y.diff(x) - y**2 + 1, y, ics={f(0): 0}))
    assert len(found) == 1 and _same(found[0], -tanh(x))


def test_autonomous_second_order_cot_family() -> None:
    # y'' = 2*y*y' (y' = y**2 + c): the family -C1/tan(C1*(C2 + x)); y(0) = 0, y'(0) = 1 is tan(x); [] before
    found = _rhs(solve_ode(y.diff(x, 2) - 2*y*y.diff(x), y, ics={f(0): 0, d(1, 0): 1}))
    assert len(found) == 1 and _same(found[0], tan(x))


def test_unique_problem_never_empty() -> None:
    # an initial value problem analytic at its point has a solution (Cauchy): not finding it is no proof of none
    from sympy_extras.functions import exp
    from sympy_extras.solvers.ivp import apply_conditions
    C1 = Symbol('C1')
    # (a family which misses the solution tan(x) of y' = 1 + y**2 through y(0) = 0, standing for a solver
    # whose family has no member through the point: [] before)
    raises(NotImplementedError, lambda: apply_conditions([Eq(y, exp(C1) + x)], y.diff(x) - 1 - y**2, y, {f(0): 0}))


# ---------------------------------------------------------------------------
# branches of a multivalued general solution: the branch through the point, with the condition on the data

def _decided(rhs: Expr, values: dict[Symbol, Expr]) -> Optional[Expr]:
    """The value of a ``Piecewise`` in the parameters at ``values``
    (``None`` for ``nan``: no solution there)."""
    from sympy_extras.core.logic import BooleanTrue
    from sympy_extras.core.numbers import nan
    from sympy_extras.functions import Piecewise
    e = rhs.subs(values)
    if isinstance(e, Piecewise):
        for p in e.args:
            if isinstance(p.cond, BooleanTrue):
                e = p.expr
                break
        else:
            raise AssertionError("undecided %s" % (e,))
    return None if e == nan else e


def _solutions_at(found: list[Eq], values: dict[Symbol, Expr]) -> list[Expr]:
    out: list[Expr] = []
    for rhs in _rhs(found):
        v = _decided(rhs, values)
        if v is not None:
            out.append(v)
    return out


def test_branch_with_symbolic_initial_value() -> None:
    # y' = x/y with y(0) = c: sqrt(c**2 + x**2) was returned for every c (checked at a positive c only)
    from sympy_extras.core import I, Integer, sqrt
    c = Symbol('c')
    found = solve_ode(y.diff(x) - x/y, y, ics={f(0): c})
    for value, expected in [(Integer(2), [sqrt(x**2 + 4)]), (Integer(-2), [-sqrt(x**2 + 4)]),
                            (I, [sqrt(x**2 - 1)]), (-I, [-sqrt(x**2 - 1)]), (Integer(0), [x, -x])]:
        got = _solutions_at(found, {c: value})
        assert len(got) == len(expected), (value, got)
        assert all(any(_same(g, e) for g in got) for e in expected), (value, got)


def test_branch_with_real_initial_value() -> None:
    # with a real datum the condition is its sign; y' = y**3 with y(0) = c is c/sqrt(1 - 2*c**2*x), 0 at c = 0
    from sympy_extras.core import Integer, sqrt
    c = Symbol('c', real=True)
    found = solve_ode(y.diff(x) - y**3, y, ics={f(0): c})
    assert len(found) == 1
    for value, expected in [(Integer(1), 1/sqrt(1 - 2*x)), (Integer(-1), -1/sqrt(1 - 2*x)), (Integer(0), Integer(0))]:
        got = _solutions_at(found, {c: value})
        assert len(got) == 1 and _same(got[0], expected, (Rational(1, 3), Rational(-2, 5))), (value, got)


def test_symbolic_initial_value_undefined_member() -> None:
    # y' = y**2 with y(0) = c: 1/(1/c - x) is undefined at c = 0, where the solution is 0
    from sympy_extras.core import Integer
    from sympy_extras.functions import Piecewise
    c = Symbol('c')
    found = _rhs(solve_ode(y.diff(x) - y**2, y, ics={f(0): c}))
    assert len(found) == 1 and isinstance(found[0], Piecewise)
    assert found[0].args[0].cond == Eq(c, 0) and found[0].args[0].expr == 0
    assert _same(_decided(found[0], {c: Integer(3)}) or Integer(0), 3/(1 - 3*x), (Rational(1, 5), Rational(-2, 5)))


def test_point_on_the_branch_locus() -> None:
    # y*y' = x with y(0) = 0: +-sqrt(x**2) (that is +-Abs(x), not differentiable at 0) before; x and -x
    found = _rhs(solve_ode(y*y.diff(x) - x, y, ics={f(0): 0}))
    assert len(found) == 2
    assert any(_same(g, x) for g in found) and any(_same(g, -x) for g in found)


def test_nonunique_problem_keeps_the_constant_solution() -> None:
    # y' = 3*y**(2/3) with y(0) = 0: x**3 only before; the solution 0 was lost
    found = _rhs(solve_ode(y.diff(x) - 3*y**Rational(2, 3), y, ics={f(0): 0}))
    assert 0 in found and any(_same(g, x**3, (Rational(1, 3), Rational(3, 7))) for g in found)


# ---------------------------------------------------------------------------
# conditions at a singular point where the exponents are symbolic: cases on their real parts

def test_symbolic_exponent_at_singular_point() -> None:
    # x*y' = k*y with y(0) = 0: 0 before; every C1*x**k for re(k) > 0
    from sympy_extras.core import Integer
    from sympy_extras.functions import Piecewise
    k = Symbol('k')
    found = _rhs(solve_ode(x*y.diff(x) - k*y, y, ics={f(0): 0}))
    assert len(found) == 1 and isinstance(found[0], Piecewise)
    C1 = Symbol('C1')
    assert _decided(found[0], {k: Integer(2)}) == C1*x**2
    assert _decided(found[0], {k: Rational(1, 2)}) == C1*x**Rational(1, 2)
    assert _decided(found[0], {k: Integer(-1)}) == 0
    assert _decided(found[0], {k: Integer(0)}) == 0


def test_euler_equation_symbolic_exponents() -> None:
    # x**2*y'' + x*y' - k**2*y = 0: C1*x**k + C2/x**k; y(0) = 0 keeps the part which tends to 0
    from sympy_extras.core import I, Integer
    k = Symbol('k')
    C1 = Symbol('C1')
    found = _rhs(solve_ode(x**2*y.diff(x, 2) + x*y.diff(x) - k**2*y, y, ics={f(0): 0}))
    assert len(found) == 1
    assert _decided(found[0], {k: Integer(2)}) == C1*x**2
    assert _decided(found[0], {k: Integer(-2)}) == C1*x**2
    assert _decided(found[0], {k: Integer(0)}) == 0
    assert _decided(found[0], {k: I}) == 0
    # y(0) = 1: only k = 0 (the constant 1)
    found = _rhs(solve_ode(x**2*y.diff(x, 2) + x*y.diff(x) - k**2*y, y, ics={f(0): 1}))
    assert _decided(found[0], {k: Integer(0)}) == 1 and _decided(found[0], {k: Integer(3)}) is None
    # a condition on the derivative: x*y' = k*y with y'(0) = 1 is x at k = 1, and has no solution otherwise
    found = _rhs(solve_ode(x*y.diff(x) - k*y, y, ics={d(1, 0): 1}))
    assert _decided(found[0], {k: Integer(1)}) == x
    assert all(_decided(found[0], {k: v}) is None for v in (Integer(0), Integer(2), Rational(1, 2), Integer(-1)))


def test_symbolic_rate_at_infinity() -> None:
    # y'' = k**2*y with y(0) = 1, y(oo) = 0: NotImplementedError before; exp(-k*x) for re(k) > 0,
    # exp(k*x) for re(k) < 0, no solution on the imaginary axis
    from sympy_extras.core import I, Integer, oo
    from sympy_extras.functions import exp
    k = Symbol('k')
    found = _rhs(solve_ode(y.diff(x, 2) - k**2*y, y, ics={f(0): 1, f(oo): 0}))
    assert len(found) == 1
    assert _same(_decided(found[0], {k: Integer(2)}) or Integer(0), exp(-2*x))
    assert _same(_decided(found[0], {k: Integer(-2)}) or Integer(0), exp(-2*x))
    assert _decided(found[0], {k: Integer(0)}) is None and _decided(found[0], {k: I}) is None


# ---------------------------------------------------------------------------
# conditions written at a symbolic point

def test_derivative_condition_at_a_symbol() -> None:
    # y(x).diff(x).subs(x, k) is Derivative(y(k), k): ValueError before
    from sympy_extras.core import Integer, pi
    from sympy_extras.functions import cos, sin
    k, L = Symbol('k'), Symbol('L')
    found = _rhs(solve_ode(y.diff(x, 2) + y, y, ics={f(0): 0, y.diff(x).subs(x, k): 1}))
    assert len(found) == 1
    assert _same(_decided(found[0], {k: Integer(1)}) or Integer(0), sin(x)/cos(1))
    assert _decided(found[0], {k: pi/2}) is None
    found = _rhs(solve_ode(y.diff(x, 2) + y, y, ics={d(1, 0): 0, y.diff(x).subs(x, L): 0}))
    C1 = Symbol('C1')
    assert _decided(found[0], {L: pi}) == C1*cos(x) and _decided(found[0], {L: Integer(1)}) == 0


# ---------------------------------------------------------------------------
# the Laplace transform method

def test_laplace_mass_not_cut_by_its_step() -> None:
    # y' + y = DiracDelta'(t - 1): DiracDelta(t - 1)*Heaviside(t - 1) before (a mass times the step at its point)
    from sympy_extras.functions import DiracDelta, Heaviside, exp
    from sympy_extras.solvers.laplace_ode import dsolve_laplace
    t = Symbol('t')
    w = Function('w')(t)
    found = dsolve_laplace(w.diff(t) + w - DiracDelta(t - 1).diff(t), w, {w.subs(t, 0): 0})
    assert found is not None
    assert found.rhs == DiracDelta(t - 1) - exp(1 - t)*Heaviside(t - 1)


def test_laplace_parameter_cases() -> None:
    # y'' + a**2*y = Heaviside(t - 1): the generic solution divides by a**2; nan at a = 0 before
    from sympy_extras.core import Integer
    from sympy_extras.functions import Heaviside, Piecewise, cos
    from sympy_extras.solvers.laplace_ode import dsolve_laplace
    t, a = Symbol('t'), Symbol('a')
    w = Function('w')(t)
    found = dsolve_laplace(w.diff(t, 2) + a**2*w - Heaviside(t - 1), w, {w.subs(t, 0): 0, w.diff(t).subs(t, 0): 0})
    assert found is not None
    rhs = found.rhs
    assert isinstance(rhs, Piecewise) and rhs.args[0].cond == Eq(a, 0)
    assert rhs.args[0].expr == (t - 1)**2*Heaviside(t - 1)/2
    generic = rhs.args[1].expr
    assert isinstance(generic, Expr)
    for p in (Rational(3, 2), Rational(5, 2)):
        v = _value((generic - (1 - cos(a*(t - 1)))/a**2).subs({a: Integer(3), t: p}))
        assert v is not None and abs(v) < 1e-20


# ---------------------------------------------------------------------------
# eigenvalue problems

def test_eigenfunctions_written_with_sqrt_lam() -> None:
    # y'' + lam*y = 0, y(0) = y(pi) = 0: C1*sinh(x*sqrt(-lam)) where I*sqrt(-lam) is an integer before
    from sympy_extras.core import Integer, pi, sqrt
    from sympy_extras.functions import Piecewise, sin
    from sympy_extras.sets.fancysets import Integers
    from sympy_extras.sets.sets import Contains
    lam = Symbol('lam')
    C1 = Symbol('C1')
    found = _rhs(solve_ode(y.diff(x, 2) + lam*y, y, ics={f(0): 0, f(pi): 0}))
    assert len(found) == 1 and isinstance(found[0], Piecewise)
    assert found[0].args[1].expr == C1*sin(sqrt(lam)*x)
    assert found[0].args[1].cond == Contains(sqrt(lam), Integers)
    assert _decided(found[0], {lam: Integer(4)}) == C1*sin(2*x)
    assert _decided(found[0], {lam: Integer(2)}) == 0


# ---------------------------------------------------------------------------
# equations of the constants solved by another route

def test_boundary_value_problem_with_logarithms() -> None:
    # y'' + y'**2 = 0, y(0) = 0, y(1) = log(2): [] before (C1 = -exp(-C2) left an equation in C2 unsolved, taken for
    # a proof of no solution); the general solution is log(A*x + B)
    from sympy_extras.functions import log
    found = _rhs(solve_ode(y.diff(x, 2) + y.diff(x)**2, y, ics={f(0): 0, f(1): log(2)}))
    assert len(found) == 1
    assert _same(found[0], log(1 + x), (Rational(1, 3), Rational(-2, 5), Rational(3, 7)))


# ---------------------------------------------------------------------------
# systems

def test_system_condition_at_infinity_with_a_symbolic_rate() -> None:
    # X' = -a*X, Y' = X, X(0) = 1, X(oo) = 0, Y(0) = 0: NotImplementedError before
    from sympy_extras.core import Integer, oo
    from sympy_extras.functions import Piecewise, exp
    from sympy_extras.solvers.ode_systems import solve_ode_system
    t, a = Symbol('t'), Symbol('a')
    X, Y = Function('X'), Function('Y')
    found = solve_ode_system([X(t).diff(t) + a*X(t), Y(t).diff(t) - X(t)], [X(t), Y(t)],
                             ics={X(0): 1, X(oo): 0, Y(0): 0})
    assert len(found) == 1
    family = found[0]
    assert isinstance(family, list)
    u, v = family[0].rhs, family[1].rhs
    assert isinstance(u, Piecewise) and isinstance(v, Piecewise)
    assert _decided(u, {a: Integer(2)}) == exp(-2*t)
    w = _decided(v, {a: Integer(2)})
    assert w is not None
    for p in (Rational(1, 3), Rational(5, 2)):
        r = _value((w - (1 - exp(-2*t))/2).subs(t, p))
        assert r is not None and abs(r) < 1e-20
    # (no solution where X does not decay)
    assert _decided(u, {a: Integer(-1)}) is None
