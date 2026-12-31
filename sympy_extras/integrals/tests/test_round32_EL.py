"""Integration round 32, task EL: indefinite elliptic integrals with a
parameter in the radicand or in the poles
(:mod:`sympy_extras.integrals.elliptic_indefinite`), by regions of the
parameter.

Every answer is checked against mpmath, at values of the parameter in each
region and at the isolated values cut between them: its derivative at
real points of the intervals where the integrand is real (and at complex
points next to them, piece by piece), and its increment over a
subinterval against ``mpmath.quad`` of the integrand (which catches a
jump inside an interval). Each of these integrals was refused before
(``None``: the signs which choose the substitution were not decided for
a parameter without assumptions)."""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Sequence

import mpmath

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import And, Boolean, BooleanFalse, BooleanTrue
from sympy_extras.core.relational import Eq, Ge, Gt, Le, Lt, gt, lt
from sympy_extras.functions import acosh, asin, sqrt
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.functions.special.elliptic_integrals import EllipticE, EllipticF, EllipticPi
from sympy_extras.integrals._ellipticfractions import VARIES, rational_between, real_roots_between, region_sign
from sympy_extras.integrals.elliptic_indefinite import elliptic_antiderivative, elliptic_by_parts
from sympy_extras.polys.numberfields.qqbar import Algebraic

x = Symbol('x')
a = Symbol('a')
b = Symbol('b')
c = Symbol('c')
k = Symbol('k')
p = Symbol('p')

MpFunction = Callable[[mpmath.mpf], mpmath.mpc]


def _r(n: int, d: int = 1) -> Rational:
    return Rational(n, d)


def _at(e: Expr, values: dict[Symbol, Expr]) -> Expr:
    rule: dict[Basic, Basic] = {s: v for s, v in values.items()}
    found = e._xreplace_evaluated(rule)
    assert isinstance(found, Expr)
    return found


def _value(e: Expr, point: Expr) -> complex:
    found = reliable_complex(e, 30, {x: point})
    assert found is not None, (e, point)
    return found


def _piece(F: Expr, point: Expr) -> Expr:
    """The expression of the ``Piecewise`` ``F`` (no parameter left)
    taken at the real ``point``."""
    if not isinstance(F, Piecewise):
        return F
    for pair in F.args:
        condition = pair.cond._xreplace_evaluated({x: point})
        assert isinstance(condition, Boolean)
        if isinstance(condition, BooleanTrue):
            return pair.expr
        assert isinstance(condition, BooleanFalse), (F, point)
    raise AssertionError('no piece at %s' % point)


def _check(F: Expr, f: Expr, values: dict[Symbol, Expr], points: Sequence[Expr],
           increments: Sequence[tuple[Expr, Expr]], mp: MpFunction) -> None:
    """At the values of the parameters: ``F' == f`` at the real points, and
    at complex points next to them for the piece taken there; the
    increments of ``F`` against the quadrature of ``mp``."""
    G, g = _at(F, values), _at(f, values)
    derivative = G.diff(x)
    for point in points:
        expected = _value(g, point)
        got = _value(derivative, point)
        assert abs(got - expected) < 1e-12 * max(1.0, abs(expected)), (values, point, got, expected)
        piece = _piece(G, point).diff(x)
        for z in (point + I/7, point - I/5):
            expected = _value(g, z)
            got = _value(piece, z)
            assert abs(got - expected) < 1e-12 * max(1.0, abs(expected)), (values, z, got, expected)
    for lower, upper in increments:
        nodes = [mpmath.mpf(float(lower)) + (mpmath.mpf(float(upper)) - mpmath.mpf(float(lower))) * i / 4
                 for i in range(5)]
        expected_ = complex(mpmath.quad(mp, nodes))
        got_ = _value(G, upper) - _value(G, lower)
        assert abs(got_ - expected_) < 1e-10 * max(1.0, abs(expected_)), (values, lower, upper, got_, expected_)


def _mp(v: Expr) -> mpmath.mpf:
    return mpmath.mpf(float(v))


def _cubic(v: Expr) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return 1/mpmath.sqrt(t**3 + _mp(v))
    return g


def _quartic(v: Expr, r: int) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return 1/mpmath.sqrt(t**4 + _mp(v)*t**2 + r)
    return g


def _modulus(v: Expr) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return mpmath.sqrt(1 - _mp(v)**2*t**2)/mpmath.sqrt(1 - t**2)
    return g


def _pairs(u: Expr, v: Expr) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return 1/mpmath.sqrt((t**2 + _mp(u))*(t**2 + _mp(v)))
    return g


def _three(u: Expr, v: Expr) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return 1/mpmath.sqrt(t*(t - _mp(u))*(t - _mp(v)))
    return g


def _pole(v: Expr) -> MpFunction:
    def g(t: mpmath.mpf) -> mpmath.mpc:
        return 1/((t**2 + _mp(v))*mpmath.sqrt(t**3 + 1))
    return g


def _elliptic(F: Expr) -> bool:
    return F.has(EllipticF) or F.has(EllipticE) or F.has(EllipticPi)


def _cases(F: Expr) -> list[Boolean]:
    """The conditions of the cases ``Eq(parameter, value)`` of ``F``."""
    assert isinstance(F, Piecewise), F
    return [pair.cond for pair in F.args if isinstance(pair.cond, Eq)]


def _cases_within(F: Expr) -> list[list[Boolean]]:
    """The equalities in the conditions of the cases of ``F``, a list by
    case."""
    assert isinstance(F, Piecewise), F
    found: list[list[Boolean]] = []
    for pair in F.args:
        condition = pair.cond
        atoms = list(condition.args) if isinstance(condition, And) else [condition]
        equalities: list[Boolean] = [atom for atom in atoms if isinstance(atom, Eq)]
        if equalities:
            found.append(equalities)
    return found


def test_region_sign_with_algebraic_ends() -> None:
    # the sign of a constant on an interval of the parameter, and the
    # points (exact algebraic numbers) where it changes or vanishes
    two = Algebraic.from_rational(2)
    sign, points = region_sign(a**2 - 8, a, None, None, [])
    assert sign == VARIES and points == [-2 * two.nth_root(2), 2 * two.nth_root(2)]
    assert region_sign(a**2 - 8, a, 2 * two.nth_root(2), None, []) == (1, [])
    assert region_sign(1/(a - 1), a, Algebraic.from_rational(0), two, [])[1] == [Algebraic.from_rational(1)]
    point = rational_between(two.nth_root(2), Algebraic.from_rational(3) / 2)
    assert two.nth_root(2) < point < Algebraic.from_rational(3) / 2
    assert real_roots_between([[Fraction(1), Fraction(0), Fraction(-2)]], Algebraic.from_rational(0), None) \
        == [two.nth_root(2)]


def test_cubic_with_the_cube_root_of_a_parameter() -> None:
    # was: None (the real root -c**(1/3) of x**3 + c, a cube root of the
    # parameter, was not in the constants); now in the real cube root of
    # c, with the case c = 0 (1/sqrt(x**3)) computed there
    f = 1/sqrt(x**3 + c)
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    assert _cases(F) == [Eq(c, 0)]
    for value, points, increments in [
            (Integer(2), [_r(-1), _r(0), _r(3)], [(_r(-6, 5), _r(5))]),
            (_r(1, 8), [_r(-2, 5), _r(1, 3), _r(7)], [(_r(-2, 5), _r(9))]),
            (Integer(-3), [_r(3, 2), _r(4), _r(11)], [(_r(3, 2), _r(10))]),
            (Integer(0), [_r(1, 2), _r(3)], [(_r(1, 2), _r(4))])]:
        _check(F, f, {c: value}, points, increments,
               _cubic(value))


def test_biquadratic_quartic_in_a_parameter() -> None:
    # x**4 + a*x**2 + 1: four real roots for a < -2, two complex pairs on
    # the imaginary axis for a > 2, two pairs off it for |a| < 2, and the
    # squares (x**2 - 1)**2 and (x**2 + 1)**2 at a = -2 and a = 2 (was:
    # None)
    f = 1/sqrt(x**4 + a*x**2 + 1)
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    assert set(_cases(F)) == {Eq(a, -2), Eq(a, 2)}
    for value, points, increments in [
            (Integer(-3), [_r(-1, 2), _r(1, 3), _r(2), _r(-5)], [(_r(-1, 2), _r(1, 2)), (_r(2), _r(8))]),
            (Integer(-1), [_r(-3), _r(0), _r(1, 2), _r(6)], [(_r(-6), _r(5))]),
            (Integer(0), [_r(-1), _r(1, 3), _r(4)], [(_r(-3), _r(4))]),
            (Integer(3), [_r(-2), _r(1, 4), _r(9)], [(_r(-5), _r(6))]),
            (Integer(2), [_r(-2), _r(1, 4)], [(_r(-5), _r(6))]),
            (Integer(-2), [_r(1, 2), _r(-3)], [(_r(-1, 2), _r(1, 2)), (_r(2), _r(6))])]:
        _check(F, f, {a: value}, points, increments,
               _quartic(value, 1))


def test_irrational_ends_of_the_regions() -> None:
    # x**4 + a*x**2 + 2 changes its configuration at a = -2*sqrt(2) and
    # a = 2*sqrt(2): the regions have algebraic ends, the cases are
    # computed there (was: None)
    f = 1/sqrt(x**4 + a*x**2 + 2)
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    assert set(_cases(F)) == {Eq(a, -2*sqrt(2)), Eq(a, 2*sqrt(2))}
    for value, points, increments in [
            (Integer(-3), [_r(-1, 2), _r(1, 3), _r(2), _r(-5)], [(_r(-1, 2), _r(1, 2)), (_r(2), _r(8))]),
            (Integer(1), [_r(-3), _r(0), _r(6)], [(_r(-6), _r(5))]),
            (Integer(4), [_r(-2), _r(1, 4), _r(9)], [(_r(-5), _r(6))])]:
        _check(F, f, {a: value}, points, increments,
               _quartic(value, 2))
    G = _at(F, {a: 2*sqrt(2)})
    g = _at(f, {a: 2*sqrt(2)})
    for point in [_r(-1), _r(1, 3), _r(4)]:
        assert abs(_value(G.diff(x), point) - _value(g, point)) < 1e-12


def test_modulus_in_a_parameter_with_two_roots() -> None:
    # sqrt(1 - k**2*x**2)/sqrt(1 - x**2), two square roots whose product
    # is sqrt(P) up to a sign on each interval (was: None, the sign was
    # not read with a parameter); the cases k = 0, 1, -1 where the
    # radicand is no longer squarefree of degree four
    f = sqrt(1 - k**2*x**2)/sqrt(1 - x**2)
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    assert set(_cases(F)) == {Eq(k, -1), Eq(k, 0), Eq(k, 1)}
    for value, points, increments in [
            (_r(1, 2), [_r(-9, 10), _r(1, 3), _r(3), _r(-5)], [(_r(-9, 10), _r(9, 10)), (_r(21, 10), _r(7))]),
            (_r(-1, 3), [_r(-1, 2), _r(4), _r(-7)], [(_r(-9, 10), _r(9, 10)), (_r(-9), _r(-4))]),
            (Integer(3), [_r(-1, 4), _r(1, 5), _r(2), _r(-3)], [(_r(-3, 10), _r(3, 10)), (_r(11, 10), _r(5))]),
            (Integer(-2), [_r(-2, 5), _r(3)], [(_r(-2, 5), _r(2, 5))]),
            (Integer(1), [_r(1, 2)], [(_r(-1, 2), _r(1, 2))]),
            (Integer(0), [_r(1, 2)], [(_r(-1, 2), _r(1, 2))])]:
        _check(F, f, {k: value}, points, increments,
               _modulus(value))


def test_regions_inside_the_assumptions() -> None:
    # under a > 0 only the cut at a = 2 is left; the conditions do not
    # repeat the assumption
    f = 1/sqrt(x**4 + a*x**2 + 1)
    F = elliptic_antiderivative(f, x, gt(a, 0))
    assert F is not None
    assert _cases(F) == [Eq(a, 2)]
    assert not F.has(lt(a, -2))
    for value in [Integer(1), Integer(3)]:
        _check(F, f, {a: value}, [_r(-1), _r(1, 2)], [(_r(-2), _r(3))],
               _quartic(value, 1))


def test_elementary_with_a_cube_root_parameter() -> None:
    # x**2/sqrt(x**3 + c) is elementary for every c (Trager's reduction):
    # the case c = 0 is the integral of x**2/sqrt(x**3)
    f = x**2/sqrt(x**3 + c)
    F = elliptic_antiderivative(f, x)
    assert F is not None
    for value in [Integer(2), Integer(-3), Integer(0)]:
        G, g = _at(F, {c: value}), _at(f, {c: value})
        for point in [_r(3, 2), _r(4)]:
            assert abs(_value(G.diff(x), point) - _value(g, point)) < 1e-12


def test_two_parameters_in_pairs_of_roots() -> None:
    # regions by the signs of a, b and a - b, which no assumption decides
    # (was: None); the cases a = 0, b = 0 and a = b, where the radicand has
    # a double root, computed there
    f = 1/sqrt((x**2 + a)*(x**2 + b))
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    assert {Eq(a, 0), Eq(b, 0), Eq(a, b)} <= {atom for condition in _cases_within(F) for atom in condition}
    for u, v, points, increments in [
            (Integer(3), _r(1, 2), [_r(-2), _r(1, 3), _r(5)], [(_r(-3), _r(4))]),
            (_r(1, 2), Integer(3), [_r(-2), _r(1, 3)], [(_r(-1), _r(2))]),
            (Integer(-2), Integer(3), [_r(2), _r(-5, 2)], [(_r(3, 2), _r(4))]),
            (Integer(3), Integer(-2), [_r(2), _r(-5, 2)], [(_r(-4), _r(-3, 2))]),
            (Integer(-2), _r(-1, 3), [_r(1, 5), _r(3), _r(-4)], [(_r(-1, 2), _r(1, 2)), (_r(2), _r(5))]),
            (_r(-1, 3), Integer(-2), [_r(1, 5), _r(3), _r(-4)], [(_r(-1, 2), _r(1, 2)), (_r(-5), _r(-2))]),
            (Integer(0), Integer(3), [_r(1), _r(-2)], [(_r(1, 2), _r(3))]),
            (Integer(2), Integer(2), [_r(1), _r(-3)], [(_r(-2), _r(2))])]:
        _check(F, f, {a: u, b: v}, points, increments, _pairs(u, v))


def test_two_parameters_in_three_real_roots() -> None:
    # x*(x - a)*(x - b): the order of 0, a and b (was: None)
    f = 1/sqrt(x*(x - a)*(x - b))
    F = elliptic_antiderivative(f, x)
    assert F is not None and _elliptic(F)
    for u, v, points, increments in [
            (Integer(3), _r(1, 2), [_r(1, 4), _r(4)], [(_r(1, 10), _r(2, 5)), (_r(7, 2), _r(8))]),
            (_r(1, 2), Integer(3), [_r(1, 4), _r(4)], [(_r(1, 10), _r(2, 5)), (_r(7, 2), _r(8))]),
            (Integer(-2), Integer(3), [_r(-1), _r(4)], [(_r(-3, 2), _r(-1, 2)), (_r(7, 2), _r(8))]),
            (Integer(-2), _r(-1, 3), [_r(-1), _r(2)], [(_r(-3, 2), _r(-1, 2)), (_r(1, 2), _r(5))]),
            (_r(-1, 3), Integer(-2), [_r(-1), _r(2)], [(_r(-3, 2), _r(-1, 2)), (_r(1, 2), _r(5))]),
            (Integer(0), Integer(3), [_r(4)], [(_r(7, 2), _r(8))]),
            (Integer(2), Integer(2), [_r(1), _r(3)], [(_r(1, 2), _r(3, 2))])]:
        _check(F, f, {a: u, b: v}, points, increments, _three(u, v))


def _increment(F: Expr, lower: Expr, upper: Expr, mp: MpFunction) -> None:
    nodes = [mpmath.mpf(float(lower)) + (mpmath.mpf(float(upper)) - mpmath.mpf(float(lower))) * i / 4
             for i in range(5)]
    expected = complex(mpmath.quad(mp, nodes))
    got = _value(F, upper) - _value(F, lower)
    assert abs(got - expected) < 1e-10 * max(1.0, abs(expected)), (F, lower, upper, got, expected)


def _sqrt_asin(t: mpmath.mpf) -> mpmath.mpc:
    return mpmath.sqrt(t)*mpmath.asin(t)


def _sqrt_acosh(t: mpmath.mpf) -> mpmath.mpc:
    return mpmath.sqrt(t)*mpmath.acosh(t)


def test_inverse_function_by_parts() -> None:
    # sqrt(x)*asin(x) is 2*x**(3/2)*asin(x)/3 minus an elliptic integral
    # (new function; indefinite_integral left it unevaluated)
    f = sqrt(x)*asin(x)
    F = elliptic_by_parts(f, x)
    assert F is not None and _elliptic(F)
    _increment(F, _r(1, 20), _r(19, 20), _sqrt_asin)
    _increment(F, _r(-4), _r(-3, 2), _sqrt_asin)
    g = sqrt(x)*acosh(x)
    G = elliptic_by_parts(g, x)
    assert G is not None and _elliptic(G)
    _increment(G, _r(6, 5), _r(5), _sqrt_acosh)
    # no inverse function, or an antiderivative of the cofactor which is
    # not algebraic
    assert elliptic_by_parts(sqrt(x), x) is None
    assert elliptic_by_parts(asin(x)/sqrt(x**3 + 1), x) is None


def test_complex_poles_in_a_parameter() -> None:
    # 1/((x**2 + p)*sqrt(x**3 + 1)) under p > 0 and under p < -8: the poles
    # +-sqrt(-p) are constants of a field with a parameter (was: None)
    f = 1/((x**2 + p)*sqrt(x**3 + 1))
    cases: list[tuple[Boolean, list[Expr], list[Expr], list[tuple[Expr, Expr]]]] = [
        (gt(p, 0), [Integer(1), _r(1, 3)], [_r(-1, 2), _r(2)], [(_r(-9, 10), _r(5))]),
        (lt(p, -8), [Integer(-9)], [_r(-1, 2), _r(1), _r(5)], [(_r(-9, 10), _r(2))])]
    for assumption, values, points, increments in cases:
        F = elliptic_antiderivative(f, x, assumption)
        assert F is not None and _elliptic(F)
        for value in values:
            _check(F, f, {p: value}, points, increments, _pole(value))
            _substituted(F, f, {p: value})


#: real values of x at which the answers are evaluated after a value of
#: the parameters is put in (those where the integrand is real)
_REAL_POINTS: list[Expr] = [_r(-7, 2), _r(-3, 2), _r(-2, 3), _r(-1, 5), _r(1, 7), _r(3, 4), _r(5, 3), _r(5, 2), _r(4),
                            _r(13, 2)]


def _substituted(F: Expr, f: Expr, values: dict[Symbol, Expr]) -> None:
    """A value of the parameters put in the answer: every comparison of
    every condition has real sides (so no evaluation order can raise
    ``NonRealComparison``), the evaluated substitution and ``subs`` do not
    raise, and the derivative is the integrand at two real points where
    the integrand is real."""
    for relation in F.atoms(Gt, Lt, Ge, Le):
        assert isinstance(relation, (Gt, Lt, Ge, Le))
        for side in (relation.lhs, relation.rhs):
            assert isinstance(side, Expr)
            at = _at(side, values)
            if not at.free_symbols:
                z = reliable_complex(at, 30)
                assert z is not None and abs(z.imag) <= 1e-25 * max(1.0, abs(z.real)), (values, relation)
    G, g = _at(F, values), _at(f, values)
    F.subs({s: v for s, v in values.items()})
    derivative = G.diff(x)
    tested = 0
    for point in _REAL_POINTS:
        expected = reliable_complex(g, 30, {x: point})
        if expected is None or abs(expected.imag) > 1e-25 * max(1.0, abs(expected.real)) or abs(expected) > 1e6:
            continue
        got = _value(derivative, point)
        assert abs(got - expected) < 1e-12 * max(1.0, abs(expected)), (values, point, got, expected)
        tested += 1
        if tested == 2:
            break
    assert tested == 2, (values, F)


def test_parameter_values_put_in_the_answers() -> None:
    # every parametric answer takes every real value of its parameters
    # (inside each region, at each cut point, on both sides of it): the
    # ends of the cells were compared with x as they are, imaginary
    # outside their region (x > -sqrt(-2*a - 4*sqrt(a**2/4 - 1))/2 at
    # a = 3 raised NonRealComparison when the condition was built)
    one: list[tuple[Expr, Symbol, list[Expr]]] = [
        (1/sqrt(x**3 + c), c, [Integer(-2), _r(-1, 3), Integer(0), _r(1, 3), Integer(2)]),
        (1/sqrt(x**4 + a*x**2 + 1), a,
         [Integer(-3), _r(-21, 10), Integer(-2), _r(-19, 10), _r(-1, 2), Integer(0), Integer(1), _r(19, 10),
          Integer(2), _r(21, 10), Integer(3)]),
        (1/sqrt(x**4 + a*x**2 + 2), a,
         [Integer(-3), -2*sqrt(Integer(2)), _r(-28, 10), Integer(0), _r(28, 10), 2*sqrt(Integer(2)), Integer(3)]),
        (sqrt(1 - k**2*x**2)/sqrt(1 - x**2), k,
         [Integer(-2), Integer(-1), _r(-1, 2), Integer(0), _r(1, 2), Integer(1), Integer(2)])]
    for f, parameter, values in one:
        F = elliptic_antiderivative(f, x)
        assert F is not None
        for value in values:
            _substituted(F, f, {parameter: value})
    grid = [Integer(-2), _r(-1, 2), Integer(0), _r(1, 2), Integer(2)]
    for f in [1/sqrt((x**2 + a)*(x**2 + b)), 1/sqrt(x*(x - a)*(x - b))]:
        F = elliptic_antiderivative(f, x)
        assert F is not None
        for u in grid:
            for v in grid:
                _substituted(F, f, {a: u, b: v})
