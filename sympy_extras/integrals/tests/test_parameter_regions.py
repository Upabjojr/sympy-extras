"""Regression tests of sympy-extras#53: the cases of several real
parameters of a definite integral, on the regions of their space cut by
a cylindrical algebraic decomposition
(:mod:`sympy_extras.integrals.parameterspace`). Every value is compared
with mpmath's quadrature at points of every region, on both sides of
every wall, and no finite value is given where the integral diverges."""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import and_, false, or_
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.core.relational import ne
from sympy_extras.functions import Piecewise, exp, log
from sympy_extras._timeout import clock
from sympy_extras.integrals.definite import _Integrator, _parameter_regions, definite_integral
from sympy_extras.settings import settings
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.parameterspace import parameter_space

t = Symbol('t')
x = Symbol('x')
a = Symbol('a', real=True)
b = Symbol('b', real=True)
p, q = Symbol('p'), Symbol('q')

_Kernel = Callable[[mpmath.mpf, mpmath.mpf, mpmath.mpf], mpmath.mpc]
_Point = tuple[Rational, Rational]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _value_at(value: Expr, point: _Point) -> Optional[complex]:
    """The number the value gives at ``(a, b) = point``; ``None`` where
    it is the unevaluated integral, an infinity or undefined."""
    at = value.subs({a: point[0], b: point[1]})
    assert not isinstance(at, Piecewise), (value, point)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    number = numeric_value(at, 80)
    assert number is not None, (value, point)
    return complex(number)


def _check(value: Expr, g: _Kernel, ends: tuple[float, float], finite: Sequence[_Point],
           divergent: Sequence[_Point],
           singular: Optional[Callable[[mpmath.mpf, mpmath.mpf], Sequence[mpmath.mpf]]] = None) -> None:
    """``value`` against the quadrature of ``g(t, a, b)`` at the points
    where the integral converges (cut at the ``singular`` points of the
    range), and no finite value at the others."""
    for point in finite:
        ca, cb = _float(point[0]), _float(point[1])
        nodes = [mpmath.mpf(ends[0]), mpmath.mpf(ends[1])]
        if singular is not None:
            nodes[1:1] = sorted(r for r in singular(ca, cb) if nodes[0] < r < nodes[1])
        if nodes[-1] == mpmath.inf:
            nodes[-1:] = [nodes[-2] + 10, mpmath.inf]
        expected = complex(mpmath.quad(lambda u: g(u, ca, cb), nodes))
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)
    for point in divergent:
        assert _value_at(value, point) is None, (value, point)


def _points(*numbers: tuple[int, int, int, int]) -> list[_Point]:
    return [(Rational(n, d), Rational(m, e)) for n, d, m, e in numbers]


def test_space_of_the_parameters() -> None:
    # #53: the walls are the zero sets of the values at the ends, the
    # discriminants, the leading coefficients and the resultants
    space = parameter_space(1 / (p * x + q), x, Integer(0), Integer(1), [p, q], [])
    assert space is not None and space.parameters == [p, q]
    assert set(space.factors) == {p, q, p + q}
    assert len(space.regions) == 6
    for region in space.regions:
        assert region.cells == 1 and len(region.samples) == 5
        for sample in region.samples:
            values = [factor.subs(sample) for factor in space.factors]
            assert all(isinstance(value, Rational) for value in values)
            assert tuple((value.p > 0) - (value.p < 0) for value in values
                         if isinstance(value, Rational)) == region.signs
    # the sign vectors of the walls are known too: 13 cells in all
    assert len(space.realised) == 13
    # a union of regions as a condition: both sides of a wall give Ne
    convergent = [i for i, region in enumerate(space.regions)
                  if dict(zip(space.factors, region.signs))[q] * dict(zip(space.factors, region.signs))[p + q] > 0]
    assert len(convergent) == 4
    condition = space.condition(convergent)
    assert condition == or_(and_(q > 0, ne(p, 0), p + q > 0), and_(q < 0, ne(p, 0), p + q < 0))
    assert space.condition([]) is false
    assert space.condition(list(range(6))) == and_(ne(p, 0), ne(q, 0), ne(p + q, 0))
    # a relation which the others imply is left out
    alone = [i for i, region in enumerate(space.regions) if all(sign > 0 for sign in region.signs)]
    assert space.condition(alone) == and_(p > 0, q > 0)
    assert set(space.linear_walls()) == {(q, Integer(0)), (p, -q), (p, Integer(0))}
    # the assumptions: only the regions in which they hold
    space = parameter_space(1 / (p * x + q), x, Integer(0), Integer(1), [p, q], [p > 0, q > 0])
    assert space is not None and len(space.regions) == 1
    # the cells of the walls which the assumptions refute do not count
    # (sympy-extras#75: under p < q the relation p - q < 0 is left out of
    # the cases of 1/((x - p)*(x - q)) over (0, 1))
    space = parameter_space(1 / ((x - p) * (x - q)), x, Integer(0), Integer(1), [p, q], [p < q])
    assert space is not None and len(space.regions) == 6
    conditions = [space.condition([i]) for i in range(len(space.regions))]
    assert (p > 1) in conditions and (q < 0) in conditions and and_(q > 1, p < 0) in conditions
    # not polynomial in the parameters, an end which is not a polynomial
    assert parameter_space(x**p / (x + q), x, Integer(0), oo, [p, q], []) is None
    assert parameter_space(1 / (x + q), x, Integer(0), sqrt(p), [p, q], []) is None
    # an end with parameters: where the pole crosses it and where the
    # ends meet are walls
    space = parameter_space(1 / (x + q), x, Integer(0), p, [p, q], [])
    assert space is not None and set(space.factors) == {p, q, p + q}
    space = parameter_space(1 / (x - 1), x, p, q, [p, q], [])
    assert space is not None and set(space.factors) == {p - 1, q - 1, p - q}


def test_refined_space() -> None:
    # #53: with b > 0 and a**2 > 4*b the two roots of t**2 + a*t + b are
    # both positive or both negative: the sign of the derivative at the
    # end 0 (Thom's lemma) separates the two parts of the region
    f = 1 / (x**2 + p * x + q)
    coarse = parameter_space(f, x, Integer(0), oo, [p, q], [])
    assert coarse is not None and set(coarse.factors) == {q, p**2 - 4 * q}
    mixed = [region for region in coarse.regions if region.cells == 2
             and dict(zip(coarse.factors, region.signs)) == {q: 1, p**2 - 4 * q: 1}]
    assert len(mixed) == 1
    fine = parameter_space(f, x, Integer(0), oo, [p, q], [], refine=True)
    assert fine is not None and set(fine.factors) == {q, p**2 - 4 * q, p}
    assert all(region.cells == 1 for region in fine.regions)
    regions = _parameter_regions(1 / (t**2 + a * t + b), t, Integer(0), oo, None)
    assert regions is not None and len(regions.space.factors) == 3
    assert all(state.divergent is not None for state in regions.states)


def test_linear_denominator() -> None:
    # #53: Integral(1/(a*t + b), (t, 0, 1)) was log((a + b)/b)/a for every
    # real a and b: I*pi at a = 1, b = -1/2, where the pole 1/2 lies in
    # the range and the integral diverges
    value = definite_integral(1 / (a * t + b), (t, 0, 1))
    _check(value, lambda u, ca, cb: 1 / (ca * u + cb), (0, 1),
           _points((1, 1, 1, 1), (-1, 1, 2, 1), (-1, 3, 1, 2), (1, 1, -3, 1), (-2, 1, -1, 1), (3, 1, 1, 7),
                   (0, 1, 2, 1), (0, 1, -3, 1)),
           _points((1, 1, -1, 2), (-1, 1, 1, 2), (1, 1, 0, 1), (1, 1, -1, 1), (-3, 1, 3, 1), (2, 1, -1, 3)))


def test_squared_linear_denominator() -> None:
    # #53: Integral(1/(a*t + b)**2, (t, 0, oo)) was 1/(a*b) for every a
    # and b: -1 at a = 1, b = -1, where the integral diverges
    value = definite_integral(1 / (a * t + b)**2, (t, 0, oo))
    _check(value, lambda u, ca, cb: 1 / (ca * u + cb)**2, (0, mpmath.inf),
           _points((1, 1, 1, 1), (3, 1, 1, 2), (-1, 1, -1, 1), (-1, 2, -5, 1)),
           _points((1, 1, -1, 1), (-1, 1, 1, 1), (0, 1, 1, 1), (2, 1, -1, 3), (1, 1, 0, 1)))


def test_quadratic_denominator_over_the_half_line() -> None:
    # #53: Integral(1/(t**2 + a*t + b), (t, 0, oo)) came back unevaluated;
    # an arctangent for a**2 < 4*b, logarithms for a**2 > 4*b with a > 0
    # and b > 0 (two negative roots), 2/a on the wall b = a**2/4
    value = definite_integral(1 / (t**2 + a * t + b), (t, 0, oo))
    _check(value, lambda u, ca, cb: 1 / (u * u + ca * u + cb), (0, mpmath.inf),
           _points((1, 1, 1, 1), (-1, 1, 1, 1), (0, 1, 2, 1), (3, 1, 1, 1), (5, 1, 1, 5), (-3, 2, 4, 1),
                   (2, 1, 1, 1), (4, 1, 4, 1)),
           _points((-3, 1, 1, 1), (1, 1, -1, 1), (-1, 1, -1, 1), (-5, 1, 1, 5), (1, 1, 0, 1), (-2, 1, 1, 1)))


def test_square_root_of_a_linear_function() -> None:
    # #53: Integral(1/sqrt(a*t + b), (t, 0, 1)) was sqrt(2) + sqrt(2)*I at
    # a = -1, b = 1/2, where it is sqrt(2) - sqrt(2)*I (the radicand
    # changes its sign inside the range)
    value = definite_integral(1 / sqrt(a * t + b), (t, 0, 1))
    _check(value, lambda u, ca, cb: 1 / mpmath.sqrt(ca * u + cb), (0, 1),
           _points((1, 1, 1, 1), (-1, 1, 1, 2), (1, 1, -1, 2), (-1, 1, 3, 1), (-1, 1, -1, 1), (2, 1, -5, 1),
                   (0, 1, 2, 1), (3, 1, 0, 1), (-2, 1, 2, 1)),
           [], lambda ca, cb: [-cb / ca] if ca != 0 else [])
    found = _value_at(value, (Integer(-1), Rational(1, 2)))
    assert found is not None and abs(found - complex(mpmath.sqrt(2), -mpmath.sqrt(2))) < 1e-12


def _check_with_ends(value: Expr, g: _Kernel, ends: Callable[[mpmath.mpf, mpmath.mpf], tuple[mpmath.mpf, mpmath.mpf]],
                     finite: Sequence[_Point], divergent: Sequence[_Point],
                     singular: Callable[[mpmath.mpf, mpmath.mpf], Sequence[mpmath.mpf]]) -> None:
    """As ``_check`` for ends which depend on the parameters, in either order."""
    for point in finite:
        ca, cb = _float(point[0]), _float(point[1])
        first, last = ends(ca, cb)
        lower, upper = min(first, last), max(first, last)
        expected = 0j
        if lower < upper:
            nodes = [lower] + sorted(r for r in singular(ca, cb) if lower < r < upper) + [upper]
            expected = complex(mpmath.quad(lambda u: g(u, ca, cb), nodes)) * (1 if first < last else -1)
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)
    for point in divergent:
        assert _value_at(value, point) is None, (value, point)


def test_end_with_a_parameter() -> None:
    # #53: Integral(1/(t**2 - a), (t, 0, b)) with real a and b came back
    # unevaluated (the regions needed rational ends): the pole sqrt(a) is
    # in the range, and the integral diverges, for b**2 >= a > 0 and at
    # a = 0; no principal value is given there
    value = definite_integral(1 / (t**2 - a), (t, 0, b))
    _check_with_ends(value, lambda u, ca, cb: 1 / (u * u - ca), lambda ca, cb: (mpmath.mpf(0), cb),
                     _points((-1, 1, 1, 1), (-1, 1, -1, 1), (-3, 1, 5, 1), (-1, 2, -7, 1), (4, 1, 1, 1), (4, 1, -1, 1),
                             (9, 1, -5, 2), (2, 1, 1, 1), (1, 1, 0, 1), (-1, 1, 0, 1)),
                     _points((1, 1, 2, 1), (1, 1, -2, 1), (4, 1, 2, 1), (4, 1, -2, 1), (0, 1, 1, 1), (0, 1, -1, 1),
                             (1, 4, 3, 1)),
                     lambda ca, cb: [])
    # the space of the two parameters: the walls a = 0, a = b**2 and b = 0
    regions = _parameter_regions(1 / (t**2 - a), t, Integer(0), b, None, True)
    assert regions is not None and len(regions.space.factors) == 3
    assert all(state.divergent is not None for state in regions.states)
    assert sum(1 for state in regions.states if state.divergent) == 2
    # the regions with rational ends are not asked for ends with parameters
    assert _parameter_regions(1 / (t**2 - a), t, Integer(0), b, None) is None


def test_ends_with_parameters_the_other_way_round() -> None:
    # #53: with an end in the parameters the range may be the other way
    # round in a region: the value there is minus the integral from the
    # upper end, compared with the quadrature of that orientation
    regions = _parameter_regions(1 / sqrt(t - a), t, Integer(0), b, None, True)
    assert regions is not None
    value = regions.complete(lambda: None)
    assert value is not None
    _check_with_ends(value.as_piecewise(nan), lambda u, ca, cb: 1 / mpmath.sqrt(u - ca),
                     lambda ca, cb: (mpmath.mpf(0), cb),
                     _points((-1, 1, 1, 1), (-1, 1, -1, 2), (1, 2, 1, 1), (2, 1, 1, 1), (-2, 1, -1, 1), (-1, 1, -3, 1),
                             (0, 1, 2, 1), (0, 1, -2, 1), (1, 1, 1, 1), (3, 1, 0, 1)), [],
                     lambda ca, cb: [ca])
    regions = _parameter_regions(1 / (t - a), t, b, Integer(1), None, True)
    assert regions is not None
    value = regions.complete(lambda: None)
    assert value is not None
    _check_with_ends(value.as_piecewise(nan), lambda u, ca, cb: 1 / (u - ca), lambda ca, cb: (cb, mpmath.mpf(1)),
                     _points((2, 1, 0, 1), (-1, 1, 0, 1), (2, 1, 3, 2), (1, 2, 3, 4), (-1, 1, -1, 2), (5, 1, 3, 1),
                             (0, 1, 3, 1)),
                     _points((1, 2, 0, 1), (2, 1, 3, 1), (1, 1, 0, 1), (0, 1, 0, 1)),
                     lambda ca, cb: [])


def test_log_over_a_quadratic_with_two_parameters() -> None:
    # #53: Integral(log(t**2 + a)/(t**2 + b), (t, 0, oo)) with real a and
    # b had a value in some of the regions with b > 0 only (fixed in
    # 872cdb4 without a test of its own): pi*log(sqrt(a) + sqrt(b))/sqrt(b)
    # for b > 0, complex for a < 0, where the argument of the logarithm
    # changes its sign at sqrt(-a); for b <= 0 the pole sqrt(-b) is in
    # the range (off the line a = b + 1, where the pole is removable:
    # the point (-2, -3) of this list was on it, and the integral
    # converges there; see test_removable_and_isolated.py)
    value = definite_integral(log(t**2 + a) / (t**2 + b), (t, 0, oo))
    _check(value, lambda u, ca, cb: mpmath.log(u * u + ca) / (u * u + cb), (0, mpmath.inf),
           _points((1, 1, 1, 1), (2, 1, 1, 2), (1, 3, 5, 1), (-1, 1, 1, 1), (-3, 1, 1, 2), (-1, 4, 4, 1), (0, 1, 1, 1),
                   (0, 1, 3, 1), (2, 1, 2, 1), (1, 1, 4, 1)),
           _points((1, 1, -1, 1), (-1, 1, -1, 1), (2, 1, 0, 1), (-2, 1, -4, 1)),
           lambda ca, cb: [mpmath.sqrt(-ca)] if ca < 0 else [])
    found = _value_at(value, (Integer(1), Integer(4)))
    assert found is not None and abs(found - mpmath.pi * mpmath.log(3) / 2) < 1e-12


def test_a_vain_search_for_an_antiderivative_is_made_once() -> None:
    # the bug: the regions of log(t**2 + a)/(t**2 + b) over (0, oo) looked
    # for an antiderivative for an eighth of the time limit and found
    # none; the methods on the whole space then made the same search,
    # under the same assumptions, for another eighth (four seconds of an
    # integral which took forty-five against a limit of thirty). The
    # regions say which integrands they searched in vain, and the
    # integrator of the same call does not search them again.
    f = log(t**2 + a)/(t**2 + b)
    regions = _parameter_regions(f, t, Integer(0), oo, None)
    assert regions is not None and not regions.searched_in_vain
    values = regions._values(regions.states[0].region.samples[0])
    assert regions._antiderivative(values) is None
    assert regions.searched_in_vain == {f}
    integrator = _Integrator(None)
    integrator.without_antiderivative = regions.searched_in_vain
    started = clock()
    assert integrator._antiderivative(f, t, Integer(0), oo, 0) is None
    spent = (clock() - started)/settings.time_scale
    assert settings.timeout is None or spent < settings.timeout/60, spent
    # (an antiderivative which is known is used all the same, and another
    # integrand is searched)
    g = 1/(t**2 + 1)
    assert integrator._antiderivative(g, t, Integer(0), oo, 0) is not None
    integrator.without_antiderivative.add(g)
    assert integrator._antiderivative(g, t, Integer(0), oo, 0) is None
    from sympy_extras.functions import atan
    assert integrator._antiderivative(g, t, Integer(0), oo, 0, known=atan(t)) is not None


def test_a_wall_on_which_the_integral_diverges_is_not_integrated() -> None:
    # the bug: log(t**2 + a)/(t**2 + b) over (0, oo) took thirty seconds
    # and more against a time limit of thirty (and lost cases on a loaded
    # machine): the wall a = b, onto whose half a = b > 0 the value of
    # the regions b > 0 continues, was integrated for a quarter of the
    # limit for its other half a = b < 0, where the pole sqrt(-b) of the
    # range is not removable and the integral diverges, and nothing came
    # of it. A cell of a wall on which the integral diverges at the
    # samples of its sides moved onto it needs no integral
    f = log(t**2 + a)/(t**2 + b)
    regions = _parameter_regions(f, t, Integer(0), oo, None)
    assert regions is not None
    walls = regions.space.linear_walls()
    diagonal = [wall for wall in walls if wall[1].free_symbols]
    assert len(diagonal) == 1
    position = regions.space.wall_position(diagonal[0])
    assert position is not None
    by_signs = {state.region.signs: state for state in regions.states}
    seen = 0
    for signs in regions.space.realised:
        if signs[position] != 0 or any(sign == 0 for i, sign in enumerate(signs) if i != position):
            continue
        sides = [by_signs.get(signs[:position] + (side,) + signs[position + 1:]) for side in (1, -1)]
        beside = [sample for side in sides if side is not None for sample in side.region.samples]
        on_wall = dict(beside[0])
        on_wall[diagonal[0][0]] = diagonal[0][1].subs(on_wall)
        negative = all(isinstance(v, Rational) and v < 0 for v in on_wall.values())
        # (a = b < 0: divergent; a = b > 0: not)
        assert regions._diverges_on(diagonal[0], signs, beside) is negative, (signs, on_wall)
        seen += 1
    assert seen == 2
    assert regions._diverges_where({q_: Integer(-1) for q_ in regions.space.parameters}) is True
    assert regions._diverges_where({q_: Integer(1) for q_ in regions.space.parameters}) is False
    # the whole integral, within its time limit (seventeen seconds of the
    # thirty where it took thirty to forty-five), with the same cases
    started = clock()
    value = definite_integral(f, (t, 0, oo))
    spent = (clock() - started)/settings.time_scale
    assert settings.timeout is None or spent < settings.timeout, spent
    assert isinstance(value, Piecewise)
    _check(value, lambda u, ca, cb: mpmath.log(u * u + ca) / (u * u + cb), (0, mpmath.inf),
           _points((1, 1, 1, 1), (2, 1, 1, 2), (-1, 1, 1, 1), (0, 1, 3, 1), (2, 1, 2, 1), (1, 1, 4, 1), (3, 1, 3, 1)),
           _points((1, 1, -1, 1), (-1, 1, -1, 1), (2, 1, 0, 1), (-2, 1, -4, 1), (-2, 1, -2, 1)),
           lambda ca, cb: [mpmath.sqrt(-ca)] if ca < 0 else [])
    # (on the wall a = b > 0 the value of the regions: pi*log(2*sqrt(b))/sqrt(b))
    found = _value_at(value, (Integer(4), Integer(4)))
    assert found is not None and abs(found - mpmath.pi*mpmath.log(4)/2) < 1e-12
    # (the isolated cases: the line a = b + 1 for b < 0, the point (1, 0), a = 0)
    found = _value_at(value, (Integer(1), Integer(0)))
    assert found is not None and abs(found - mpmath.pi) < 1e-12
    found = _value_at(value, (Integer(0), Integer(4)))
    assert found is not None and abs(found - mpmath.pi*mpmath.log(4)/4) < 1e-12


def test_a_wall_which_the_assumptions_leave_out_has_no_case() -> None:
    # the bug: 1/(x**2 - 1) over (p, q) under p < q had the case
    # (0, Eq(p, q)), which contradicts the assumption, once the walls
    # p = 1, q = 1, p = -1 and q = -1, on which the integral diverges,
    # were no longer integrated and the wall p = q was among those which
    # are: the assumption on that wall, q < q, is not written false for
    # symbols which are not declared real, and the empty range gave 0
    from sympy_extras.core.relational import Eq
    from sympy_extras.core.logic import or_ as either
    lower, upper = Symbol('p'), Symbol('q')
    f = 1/(x**2 - 1)
    value = definite_integral(f, (x, lower, upper), lower < upper)
    assert isinstance(value, Piecewise) and not value.atoms(Eq)
    assert [pair.cond for pair in value.args[:-1]] \
        == [either(lower > 1, upper < -1, and_(lower > -1, upper < 1))]
    assert isinstance(value.args[-1].expr, Integral)


def test_isolated_real_point_of_a_wall() -> None:
    # the bug: no case at a = 1, b = 0, where the two quadratics are equal:
    # the one real point of a**2 + a*b**2 - 2*a + 1 = 0 in its region
    value = definite_integral(1/((a + t**2)*(t**2 - b*t + 1)), (t, -1, 1))
    assert isinstance(value, Piecewise)
    _check(value, lambda u, ca, cb: 1/((ca + u*u)*(u*u - cb*u + 1)), (-1, 1),
           _points((1, 1, 0, 1), (2, 1, 0, 1), (1, 2, 0, 1), (1, 1, 1, 1), (1, 1, -1, 1), (-3, 1, 1, 2)),
           _points((-1, 2, 0, 1), (1, 1, 3, 1)))


def test_rational_function_over_the_whole_line() -> None:
    # the bug: no value at all, the limits at -oo not being found in time
    value = definite_integral(1/((t**2 - a*t + 1)*(t**2 - b*t + 1)), (t, -oo, oo))
    assert isinstance(value, Piecewise)
    _check(value, lambda u, ca, cb: 1/((u*u - ca*u + 1)*(u*u - cb*u + 1)), (-mpmath.inf, mpmath.inf),
           _points((0, 1, 1, 1), (-1, 2, 3, 2), (3, 2, -3, 2), (1, 1, 1, 1), (0, 1, 0, 1)),
           _points((3, 1, 0, 1), (0, 1, -3, 1)))


def test_wall_with_a_double_pole_beside_a_quadratic() -> None:
    # the bug: the walls a = -2 and b = 4 had no value, the antiderivative
    # with the parameter not being found in their time
    value = definite_integral(1/((t**2 - a*t + 1)*(t**2 + b*t + b)), (t, 0, oo))
    assert isinstance(value, Piecewise)
    _check(value, lambda u, ca, cb: 1/((u*u - ca*u + 1)*(u*u + cb*u + cb)), (0, mpmath.inf),
           _points((-2, 1, 1, 1), (-2, 1, 6, 1), (-3, 1, 4, 1), (1, 1, 4, 1), (-1, 1, 1, 1), (0, 1, 1, 1), (-3, 1, 5, 1)),
           _points((3, 1, 1, 1), (0, 1, -1, 1)))


def test_exponentials_of_two_parameters() -> None:
    # the bug: no value at all, the space of two parameters being refused
    # for an integrand with an exponential
    value = definite_integral(exp(-b**2*t)/sqrt(a + t), (t, 0, 2))
    assert isinstance(value, Piecewise) and not value.has(Integral)
    _check(value, lambda u, ca, cb: mpmath.exp(-cb*cb*u)/mpmath.sqrt(mpmath.mpc(ca + u)), (0, 2),
           _points((1, 1, 1, 1), (-1, 1, -2, 1), (-3, 1, 1, 2), (-2, 1, 1, 1), (-2, 1, 0, 1), (0, 1, 1, 1), (0, 1, 0, 1),
                   (-1, 1, 0, 1), (5, 1, 0, 1), (-4, 1, 0, 1), (5, 1, -3, 2)), [], lambda ca, cb: [-ca])
    value = definite_integral(exp(-a*t)/(t + b)**2, (t, 0, oo))
    assert isinstance(value, Piecewise)
    _check(value, lambda u, ca, cb: mpmath.exp(-ca*u)/(u + cb)**2, (0, mpmath.inf),
           _points((1, 1, 1, 1), (0, 1, 2, 1), (5, 1, 1, 3), (1, 4, 4, 1)),
           _points((1, 1, 0, 1), (1, 1, -1, 1), (-1, 1, 1, 1), (0, 1, -1, 1)))


def test_curved_wall_between_two_values() -> None:
    # the bug: 1/((t**2 + b**2)*(a*t**2 + 1)) over (0, oo) had the condition Ne(a*b**2, 1) and no case for
    # a = 1/b**2, where it is pi/(4*Abs(b)) (nor was the missing case named)
    value = definite_integral(1 / ((t**2 + b**2) * (a * t**2 + 1)), (t, 0, oo))
    _check(value, lambda u, ca, cb: 1 / ((u**2 + cb**2) * (ca * u**2 + 1)), (0, mpmath.inf),
           _points((1, 1, 1, 1), (1, 1, -1, 1), (1, 4, 2, 1), (4, 1, -1, 2), (2, 1, 1, 1), (1, 2, -1, 1), (0, 1, 3, 1)),
           _points((-1, 1, 1, 1), (1, 1, 0, 1), (0, 1, 0, 1)))
