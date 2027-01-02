"""Tests of the complex isolated values of the parameters
(``settings.complex_special_values``, :mod:`sympy_extras._special_values`):
for a parameter not known to be real, the exact non-real roots of the linear
and quadratic factors of what makes a closed form undefined, and the
singular points ``+-I`` of ``atan`` and ``acot``, get cases. Each value is
checked at its point against an independent computation (a known closed
form, a quadrature, a derivative, a substitution into the equation)."""
from __future__ import annotations

from typing import Optional

from sympy_extras._numeric import reliable_complex
from sympy_extras._special_values import Point, special_points, with_special_values
from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.core import Eq, Function, I, Integer, Rational, Symbol, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean, true
from sympy_extras.functions import acot, atan, exp, log, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise, piecewise
from sympy_extras.settings import configure, settings

a, b, k, n, x = Symbol('a'), Symbol('b'), Symbol('k'), Symbol('n'), Symbol('x')


def _value_at(value: Expr, point: Point) -> Expr:
    """The branch of a ``Piecewise`` taken at the point, evaluated there:
    the first whose condition is true at the point."""
    assert isinstance(value, Piecewise)
    rule: dict[Basic, Basic] = {s: v for s, v in point.items()}
    for pair in value.args:
        if pair.cond._xreplace_evaluated(rule) == true:
            evaluated = pair.expr._xreplace_evaluated(rule)
            assert isinstance(evaluated, Expr)
            return evaluated
    raise AssertionError("no branch is taken at %s" % (point,))


def _close(u: Expr, v: Expr) -> bool:
    """Whether two numbers agree to 25 digits."""
    p, q = reliable_complex(u, 30), reliable_complex(v, 30)
    assert p is not None and q is not None, (u, v)
    return abs(p - q) <= 1e-25 * max(1.0, abs(q))


def _cases(value: Expr) -> list[Boolean]:
    """The conditions of the branches of ``value``."""
    return [pair.cond for pair in value.args] if isinstance(value, Piecewise) else []


def _zero(point: Point, assumptions: Assumptions) -> Optional[Expr]:
    return Integer(0)


def test_the_setting_is_on_by_default() -> None:
    assert settings.complex_special_values is True
    with configure(complex_special_values=False):
        assert settings.complex_special_values is False
    assert settings.complex_special_values is True


def test_complex_roots_of_linear_and_quadratic_factors() -> None:
    # the bug: 1/(a**2 + 1) had no candidate at all, its zeros +-I being complex
    assert special_points(1/(a**2 + 1), [a], complex_points=False) == []
    assert special_points(1/(a**2 + 1), [a], complex_points=True) == [{a: -I}, {a: I}]
    with configure(complex_special_values=True):
        assert special_points(1/(a**2 + 1), [a]) == [{a: -I}, {a: I}]
        # a linear factor with a complex coefficient, a quadratic one with complex roots
        assert special_points(1/(a + I), [a]) == [{a: -I}]
        points = special_points(1/(2*a**2 - 2*a + 1), [a])
        assert len(points) == 2 and {a: Rational(1, 2) - I/2} in points and {a: Rational(1, 2) + I/2} in points
        # the real points first, then the complex ones: a**3 - 1 = (a - 1)*(a**2 + a + 1)
        points = special_points(1/(a**3 - 1), [a])
        assert len(points) == 3 and points[0] == {a: Integer(1)}
        assert {a: Rational(-1, 2) - sqrt(3)*I/2} in points and {a: Rational(-1, 2) + sqrt(3)*I/2} in points
        # two parameters: the real point of a**2 + b**2, not the complex hyperplanes a = +-I*b, no isolated values
        assert special_points(1/(a**2 + b**2), [a, b]) == [{a: 0, b: 0}]
        assert special_points(1/(a - I*b), [a, b]) == []


def test_no_complex_roots_of_higher_degree_nor_of_transcendental_factors() -> None:
    with configure(complex_special_values=True):
        # an irreducible cubic: its real root only, no CRootOf case
        points = special_points(1/(a**3 - 2), [a])
        assert points == [{a: 2**Rational(1, 3)}]
        # an irreducible quartic: nothing
        assert special_points(1/(a**4 + 2*a**2 + 2), [a]) == []
        # exp(k) = 1 at k = 0 only, not at the complex 2*I*pi*m
        assert special_points(1/(exp(k) - 1), [k]) == [{k: 0}]


def test_atan_and_acot_are_singular_at_plus_minus_i() -> None:
    assert special_points(atan(a), [a], complex_points=False) == []
    with configure(complex_special_values=True):
        assert special_points(atan(a), [a]) == [{a: -I}, {a: I}]
        assert special_points(acot(2*a), [a]) == [{a: -I/2}, {a: I/2}]


def test_parameters_known_to_be_real_get_no_complex_points() -> None:
    r = Symbol('r', real=True)
    p = Symbol('p', positive=True)
    with configure(complex_special_values=True):
        assert special_points(1/(r**2 + 1), [r]) == []
        assert special_points(1/(p**2 + 1), [p]) == []
        # real by the assumptions
        assert special_points(1/(a**2 + 1), [a], a > 0) == []
        assert special_points(1/(a**2 + 1), [a], a < 1) == []
        # an assumption which does not make a real: the points stay
        from sympy_extras.core.relational import Ne
        assert special_points(1/(a**2 + 1), [a], Ne(a, 0)) == [{a: -I}, {a: I}]


def test_complex_cases_of_with_special_values() -> None:
    value = 1/(k**2 + 1)
    assert with_special_values(value, [k], None, _zero, complex_points=False) == value
    found = with_special_values(value, [k], None, _zero, complex_points=True)
    assert _value_at(found, {k: I}) == 0 and _value_at(found, {k: -I}) == 0
    assert _value_at(found, {k: Integer(2)}) == Rational(1, 5)


def test_complex_points_come_after_the_real_ones() -> None:
    # with room for one point, the real one takes it
    value = 1/((k - 2)*(k**2 + 1))
    found = with_special_values(value, [k], None, _zero, complex_points=True, max_points=1)
    assert _cases(found) == [Eq(k, 2), true]


def test_equations_of_the_branches_decided_at_complex_points() -> None:
    # the bug: the case Eq(2*a**2 - 2*a, -1) was undecided at a = 1/2 + I/2 (2*(1/2 + I/2)**2 - 1 - I, the power
    # of a complex sum unexpanded), and its points got a second case with the same value
    generic = (1 - (2*a**2 - 2*a + 2)**(n + 1))/(-2*a**2 + 2*a - 1)
    value = piecewise((n + 1, Eq(2*a**2 - 2*a, -1)), (generic, true))
    assert with_special_values(value, [a], None, lambda point, assumptions: n + 1, complex_points=True) == value


def test_definite_integral_of_atan_at_plus_minus_i() -> None:
    from sympy_extras.integrals.definite import definite_integral
    # the bug: Piecewise((0, Eq(a, 0)), (atan(a) - log(a**2 + 1)/(2*a), True)) is zoo at a = +-I, where the
    # integral of atan(a*x) = I*atanh(x) over (0, 1) is I*log(2)
    with configure(complex_special_values=True):
        found = definite_integral(atan(a*x), (x, 0, 1))
    assert _value_at(found, {a: I}) == I*log(2)
    assert _value_at(found, {a: -I}) == -I*log(2)
    assert _value_at(found, {a: Integer(0)}) == 0
    # the generic branch elsewhere: the integral at a = 1 is pi/4 - log(2)/2
    assert _close(_value_at(found, {a: Integer(1)}), pi/4 - log(2)/2)
    # a real parameter: no complex case
    r = Symbol('r', real=True)
    with configure(complex_special_values=True):
        assert all(c.free_symbols <= {r} and not c.has(I) for c in _cases(definite_integral(atan(r*x), (x, 0, 1))))


def test_definite_integrals_at_roots_of_quadratic_factors() -> None:
    from sympy_extras.integrals.definite import definite_integral
    with configure(complex_special_values=True):
        # (exp(c) - 1)/c, c = 2*a**2 - 2*a + 1, was 0/0 at a = (1 +- I)/2, where the integrand is 1
        found = definite_integral(exp((2*a**2 - 2*a + 1)*x), (x, 0, 1))
        for v in (Rational(1, 2) + I/2, Rational(1, 2) - I/2):
            assert _value_at(found, {a: v}) == 1
        # log(a**2 + 1) in the generic value was log(0) at a = +-I, where the integrand is log(x**2 - 1) =
        # log(1 - x**2) + I*pi on (0, 1): its integral is 2*log(2) - 2 + I*pi
        found = definite_integral(log(x**2 + a**2), (x, 0, 1))
        for v in (I, -I):
            assert _close(_value_at(found, {a: v}), 2*log(2) - 2 + I*pi)


def test_indefinite_integral_at_plus_minus_i() -> None:
    from sympy_extras.integrals.indefinite import indefinite_integral
    # the bug: exp(x*(a**2 + 1))/(a**2 + 1) at a = +-I is zoo, where an antiderivative of 1 is x
    with configure(complex_special_values=True):
        found = indefinite_integral(exp((a**2 + 1)*x), x)
    for v in (I, -I):
        assert expand(_value_at(found, {a: v}).diff(x)) == 1


def test_limit_cases_at_plus_minus_i() -> None:
    from sympy_extras.core.limits import limit
    # the bug: limit(x/(x + a**2 + 1), x, 0, cases=True) was 0 for every a, and it is 1 at a = +-I, where the
    # expression is 1
    with configure(complex_special_values=False):
        assert limit(x/(x + a**2 + 1), x, 0, cases=True) == 0
    with configure(complex_special_values=True):
        found = limit(x/(x + a**2 + 1), x, 0, cases=True)
    assert _value_at(found, {a: I}) == 1 and _value_at(found, {a: -I}) == 1
    assert _value_at(found, {a: Integer(3)}) == 0


def test_linear_recurrence_at_plus_minus_i() -> None:
    from sympy_extras.solvers.recurr import rsolve_linear
    y = Function('y')
    # the bug: C0*(a**2 + 2)**n - 1/(a**2 + 1) is zoo at a = +-I, where y(n + 1) - y(n) = 1 gives C0 + n
    with configure(complex_special_values=True):
        found = rsolve_linear(y(n + 1) - (a**2 + 2)*y(n) - 1, y(n))
    assert found is not None
    for v in (I, -I):
        at = _value_at(found, {a: v})
        assert expand(_value_at(found, {a: v, n: n + 1}) - at) == 1


def test_general_solutions_of_odes_at_complex_double_roots() -> None:
    from sympy_extras.solvers.ode import solve_ode
    f = Function('y')(x)
    C1, C2 = Symbol('C1'), Symbol('C2')
    # the bug: C1*exp(x*(-a - sqrt(a**2 + 1))) + C2*exp(x*(-a + sqrt(a**2 + 1))), the general solution of y'' +
    # 2*a*y' - y = 0, is no longer general at a = +-I, where the characteristic roots meet at -a
    with configure(complex_special_values=True):
        found = solve_ode(Eq(f.diff(x, 2) + 2*a*f.diff(x) - f, 0), f)
    assert len(found) == 1
    for v in (I, -I):
        at = _value_at(found[0].rhs, {a: v})
        residual = at.diff(x, 2) + 2*v*at.diff(x) - at
        assert expand(residual) == 0
        # two independent solutions: the Wronskian of the coefficients of C1 and C2 is not zero
        u1, u2 = at.diff(C1), at.diff(C2)
        assert expand(u1*u2.diff(x) - u2*u1.diff(x)) != 0
    # y'' + y = exp(a*x) resonates at a = +-I, where the particular solution exp(a*x)/(a**2 + 1) is zoo
    with configure(complex_special_values=True):
        found = solve_ode(Eq(f.diff(x, 2) + f, exp(a*x)), f)
    assert len(found) == 1
    for v in (I, -I):
        at = _value_at(found[0].rhs, {a: v})
        assert expand((at.diff(x, 2) + at - exp(v*x)).rewrite(exp)) == 0



def test_linear_recurrence_system_at_plus_minus_i() -> None:
    from sympy_extras.solvers.recurrence_systems import rsolve_linear_system
    y1, y2 = Function('y1')(n), Function('y2')(n)
    # the bug: the generic solution, in powers of sqrt(1/(a**2 + 1)), is undefined at a = +-I, where the first
    # equation is -y2(n) = 0 and the second gives y1(n) = y2(n + 1): the only solution is y1 = y2 = 0
    with configure(complex_special_values=True):
        found = rsolve_linear_system([(a**2 + 1)*y1.subs(n, n + 1) - y2, y2.subs(n, n + 1) - y1], [y1, y2])
    assert found is not None
    for v in (I, -I):
        assert _value_at(found[y1], {a: v}) == 0
        assert _value_at(found[y2], {a: v}) == 0


def test_limit_cases_real_points_before_complex_ones() -> None:
    from sympy_extras.core.limits import limit
    # the bug: the points of the parts were tried in their order, and a = -I took the place of a = 4 among those
    # tried (the limit is 1 at each of a = 1, 2, 3, 4, I, -I)
    e = x/(x + a**2 + 1) + x/(x + (a - 1)*(a - 2)*(a - 3)*(a - 4)*(a - 5)*(a - 6))
    with configure(complex_special_values=True):
        found = limit(e, x, 0, cases=True)
    for v in (1, 2, 3, 4):
        assert _value_at(found, {a: Integer(v)}) == 1


def test_matrix_cases_keep_real_parameters() -> None:
    from sympy_extras.matrices import ExprMatrix
    from sympy_extras.matrices.parametric import parametric_cases
    # the rank of [[1, a], [-a, 1]] is 1 at a = +-I, but the cases of the matrices are those of real parameters
    # (sympy_extras.matrices.parametric): the setting does not add them
    with configure(complex_special_values=True):
        assert parametric_cases(ExprMatrix.from_rows([[1, a], [-a, 1]]), 'rank') == [(true, 2)]


def test_points_of_factors_with_complex_coefficients() -> None:
    # (reported by the matrices agent B40M) the eigenvalues I*a and 1 of [[I*a, 1], [0, 1]] meet at a = -I
    assert special_points(1/(I*a - 1), [a], complex_points=True) == [{a: -I}]
    assert special_points(1/(I*a - 1), [a], complex_points=False) == []
    # the bug: a = (1 - I)*(b + I*b)/2, the solution of (1 + I)*(a - b) = 0, was not seen to be the real point a = b
    assert special_points(1/(a - b + I*(a - b)), [a, b], complex_points=False) == [{a: b}]
    # the points are simplified: 1/2 - I/2, not (1 - I)/2
    assert special_points(1/((1 + I)*a - 1), [a], complex_points=True) == [{a: Rational(1, 2) - I/2}]
    # roots with nested radicals are left out: those of (1 + I)*a**2 + 2 are
    # +-2**(1/4)*(sqrt(1/2 - sqrt(2)/4) + I*sqrt(sqrt(2)/4 + 1/2))
    assert special_points(1/((1 + I)*a**2 + 2), [a], complex_points=True) == []
    assert special_points(1/(a**2 - 2*I*a - 2), [a], complex_points=True) == [{a: -1 + I}, {a: 1 + I}]
