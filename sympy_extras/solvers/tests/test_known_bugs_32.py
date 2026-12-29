"""Regression tests of the known bugs of batch 32 in the solvers:
inequalities with the inverse hyperbolic (and trigonometric) functions,
inverted on the pieces of their real domain where they are monotone
(sympy/sympy#32063 IT3), and the rational solutions of a Riccati equation
whose local exponents are in the field of the constants
(sympy/sympy#32046 DR5), the general solution of a Riccati equation with
a single rational solution (sympy/sympy#32046 DR9), and the equations
and the inequality of cos(x/2)*cos(x + pi/4)*cot(x/2) (sympy/sympy#32063
IT15). Every solution set is checked by sampling points inside, outside
and at its ends with mpmath, every root against the changes of sign on a
grid, every Riccati solution by substitution."""
from __future__ import annotations

from typing import Callable, Optional

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.assumptions.solve import solve
from sympy_extras.core import E, Eq, Function, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import expand
from sympy_extras.core.logic import Boolean
from sympy_extras.functions import abs_, acosh, acot, acoth, asec, asech, asinh, atanh, cos, cot
from sympy_extras.integrals.integral import Integral
from sympy_extras.polys.polytools import cancel
from sympy_extras.sets import ConditionSet, FiniteSet, Interval, Reals, Set, Union
from sympy_extras.sets.fancysets import ImageSet, Integers
from sympy_extras.settings import configure
from sympy_extras.solvers.first_order import riccati_ode
from sympy_extras.solvers.kovacic import rational_riccati
from sympy_extras.solvers.solveset import solveset

x = Symbol('x', real=True)
X = Symbol('X')

def _real(f: Callable[[mpmath.mpf], mpmath.mpc]) -> Callable[[mpmath.mpf], Optional[mpmath.mpf]]:
    """A real function at a real point: its value, ``None`` where it is
    not defined or not real (mpmath's principal values)."""
    def value(v: mpmath.mpf) -> Optional[mpmath.mpf]:
        try:
            w = mpmath.mpc(f(v))
        except (ZeroDivisionError, ValueError):
            return None
        if abs(w.imag) > mpmath.mpf(10)**-25 or not mpmath.isfinite(w.real):
            return None
        return w.real
    return value


def _where(f: Callable[[mpmath.mpf], Optional[mpmath.mpf]],
           test: Callable[[mpmath.mpf], bool]) -> Callable[[mpmath.mpf], bool]:
    """The relation ``test(f(v))``, false where ``f`` is not defined."""
    def holds(v: mpmath.mpf) -> bool:
        value = f(v)
        return value is not None and test(value)
    return holds


def _ends(s: Set) -> list[Expr]:
    if isinstance(s, Interval):
        return [e for e in (s.start, s.end) if e.is_finite is True]
    if isinstance(s, FiniteSet):
        return [e for e in s.args if isinstance(e, Expr)]
    if isinstance(s, Union):
        return [e for a in s.args if isinstance(a, Set) for e in _ends(a)]
    return []


def _check(found: Set, holds: Callable[[mpmath.mpf], bool]) -> int:
    """The membership of sample points (around the ends of the set, at
    them, and at fixed points) against the relation evaluated by mpmath."""
    assert not found.has(ConditionSet), found
    points: list[Rational] = [Rational(k, 8) for k in range(-40, 41)]
    for end in _ends(found):
        value = reliable_complex(end, 30)
        assert value is not None
        for offset in (0, 10**-9, -10**-9, 10**-3, -10**-3):
            q = mpmath.mpf(value.real) + offset
            points.append(Rational(int(q*10**15), 10**15))
    checked = 0
    for p in points:
        member = found.contains(p)
        if member not in (True, False):
            continue
        assert bool(member) == holds(mpmath.mpf(p.p)/p.q), (found, p)
        checked += 1
    return checked


def _both(relation: Boolean) -> list[Set]:
    return [solve(relation, x), solveset(relation, x, Reals)]


def test_acoth_inequalities() -> None:
    # acoth(x) > 0 and the others were ConditionSets; SymPy gives [1, oo):
    # acoth(1) is oo, and 1 is no solution
    f = _real(lambda v: mpmath.atanh(1/v))
    for found in _both(acoth(x) > 0):
        assert found == Interval(Integer(1), oo, True, True)
        assert _check(found, _where(f, lambda w: w > 0)) > 80
    for found in _both(acoth(x) < 0):
        assert _check(found, _where(f, lambda w: w < 0)) > 80
        assert found.contains(Integer(-1)) == False
    for found in _both(1/acoth(x) >= 0):
        assert _check(found, _where(f, lambda w: 1/w >= 0)) > 80
        assert found.contains(Integer(-1)) == False and found.contains(Integer(1)) == False


def test_atanh_and_asech_inequalities() -> None:
    # (atanh(v**2 - 1) as log(v**2/(2 - v**2))/2: 1 + (v**2 - 1) loses v**2 at
    # small v in floating point)
    f = _real(lambda v: mpmath.log(v*v/(2 - v*v))/2 if 0 < v*v < 2 else mpmath.mpc(0, 1))
    for found in _both(atanh(x**2 - 1) < 0):
        assert _check(found, _where(f, lambda w: w < 0)) > 80
        assert found.contains(Integer(0)) == False
    g = _real(lambda v: mpmath.acosh(1/abs(v)))
    for found in _both(asech(abs_(x)) >= 5):
        assert _check(found, _where(g, lambda w: w >= 5)) > 80
        assert found.contains(Integer(0)) == False


def test_other_inverse_function_inequalities() -> None:
    # acosh(x) < 2, atanh(x) > 1, acot(x) > 0 and asec(x) > 1 were ConditionSets
    cases: list[tuple[Boolean, Callable[[mpmath.mpf], bool]]] = []
    a = _real(mpmath.acosh)
    cases.append((acosh(x) < 2, _where(a, lambda w: w < 2)))
    t = _real(mpmath.atanh)
    cases.append((atanh(x) > 1, _where(t, lambda w: w > 1)))
    c = _real(lambda v: mpmath.pi/2 if v == 0 else mpmath.atan(1/v))
    cases.append((acot(x) > 0, _where(c, lambda w: w > 0)))
    s = _real(lambda v: mpmath.acos(1/v))
    cases.append((asec(x) > 1, _where(s, lambda w: w > 1)))
    h = _real(mpmath.asinh)
    cases.append((asinh(1 - 2*x) <= Rational(1, 2), _where(lambda v: h(1 - 2*v), lambda w: w <= 0.5)))
    for relation, holds in cases:
        for found in _both(relation):
            assert _check(found, holds) > 80


def test_riccati_with_exponents_in_the_constants() -> None:
    # rational_riccati((pi**2 - pi)/x**2, x) was []: the local exponents pi
    # and 1 - pi are no rationals, and the roots 1/2 +- sqrt(4*pi**2 - 4*pi +
    # 1)/2 were not denested
    for r, expected in (((pi**2 - pi)/X**2, {pi/X, (1 - pi)/X}), ((E**2 + E)/X**2, {-E/X, (1 + E)/X})):
        found = rational_riccati(r, X)
        assert set(found) == expected
        for omega in found:
            assert cancel(omega.diff(X) + omega**2 - r) == 0


def test_riccati_with_a_single_hyperexponential_solution() -> None:
    # riccati_ode gave no solution after 274 s: dsolve_linear tried the
    # non-elementary integral of the second solution twice, up to the time
    # limit (sympy/sympy#32046 DR9 eq2); the rational solution is
    # -2*x - 2 - 1/(x - 2)
    f = Function('f')(X)
    c = (-8*X**4 + 18*X**3 + 8*X**2 - 15*X - 19)/(X**2 - 4*X + 4)
    # (a short limit: the integral of the second solution has no closed form, which Risch's algorithm proves, and
    # it is tried for a tenth of the limit: 4.6 s, it was 65 s, test_known_bugs_33)
    with configure(timeout=10.0):
        found = riccati_ode(f.diff(X) - f - 2*f**2 - c, f)
    assert isinstance(found, Eq) and found.lhs == f
    y = as_expr(found.rhs)
    integrals = [i for i in y.atoms(Integral) if isinstance(i, Integral)]
    assert len(integrals) == 1
    C1 = Symbol('C1')
    assert cancel(y.subs(C1, 0) - (-2*X - 2 - 1/(X - 2))) == 0
    # the integral randomised: any antiderivative F of its integrand
    F = Function('F')(X)
    integrand = integrals[0].function
    antiderivative: dict[Basic, Basic] = {integrals[0]: F}
    z = as_expr(y.subs(antiderivative))
    derivative: dict[Basic, Basic] = {F.diff(X): integrand}
    residual = as_expr(as_expr(z.diff(X) - z - 2*z**2 - c).subs(derivative))
    assert cancel(residual) == 0


def _value(e: Expr) -> mpmath.mpf:
    value = reliable_complex(e, 30)
    assert value is not None
    return mpmath.mpf(value.real)


def _sign_changes(g: Callable[[mpmath.mpf], mpmath.mpf], low: mpmath.mpf, high: mpmath.mpf,
                  n: int) -> list[mpmath.mpf]:
    found: list[mpmath.mpf] = []
    previous = 0
    for i in range(1, n):
        v = low + (high - low)*i/n
        s = int(mpmath.sign(g(v)))
        if previous != 0 and s != 0 and s != previous:
            found.append(v)
        previous = s
    return found


def test_trigonometric_product_with_a_shifted_angle() -> None:
    # cos(x/2)*cos(x + pi/4)*cot(x/2): the inequality took 9-13 s to give a
    # ConditionSet, the equation and the equation of the derivative on [0,
    # 4*pi] were ConditionSets (sympy/sympy#32063 IT15). cos(x + pi/4) is
    # expanded, the half-angle substitution w = tan(x/4) gives a polynomial
    # over QQ(sqrt(2)), and its real roots are those of its norm which it
    # shares
    f = cos(x/2)*cos(x + pi/4)*cot(x/2)

    def F(v: mpmath.mpf) -> mpmath.mpf:
        return mpmath.cos(v/2)*mpmath.cos(v + mpmath.pi/4)*mpmath.cot(v/2)

    window = Interval(Integer(0), 4*pi)
    four_pi = 4*mpmath.pi
    roots = solve(Eq(f, 2), x, domain=window)
    assert isinstance(roots, FiniteSet) and len(roots.args) == 2
    values = sorted(_value(as_expr(r)) for r in roots.args)
    # (the change of sign at 2*pi is the pole)
    changes = _sign_changes(lambda v: F(v) - 2, mpmath.mpf(0), four_pi, 2000)
    assert len(changes) == 3 and abs(changes[2] - 2*mpmath.pi) < 0.01
    for value, change in zip(values, changes):
        assert abs(F(value) - 2) < 1e-10 and abs(value - change) < 0.01
    # the periodic family over the reals: the roots in [0, 4*pi) plus 4*pi*k
    family = solve(Eq(f, 2), x)
    assert isinstance(family, Union) and len(family.args) == 2
    starts: list[mpmath.mpf] = []
    for member in family.args:
        assert isinstance(member, ImageSet) and member.base_sets == (Integers,)
        k = member.variables[0]
        image = as_expr(member.image)
        assert expand(image.diff(k)) == 4*pi
        starts.append(_value(as_expr(image.subs(k, 0))))
    assert all(abs(a - b) < 1e-20 for a, b in zip(sorted(starts), values))
    critical = solve(Eq(f.diff(x), 0), x, domain=window)
    assert isinstance(critical, FiniteSet) and len(critical.args) == 6
    derivative = lambda v: mpmath.diff(F, v)
    changes = _sign_changes(derivative, mpmath.mpf(0), four_pi, 2000)
    for value, change in zip(sorted(_value(as_expr(r)) for r in critical.args), changes):
        assert abs(derivative(value)) < 1e-10 and abs(value - change) < 0.01
    below = solve(f < 2, x)
    checked = 0
    for i in range(-60, 60):
        v = Rational(i*7, 23)
        member = below.contains(v)
        if i == 0:
            continue
        assert member in (True, False)
        assert bool(member) == bool(F(mpmath.mpf(i*7)/23) < 2), v
        checked += 1
    assert checked > 100
