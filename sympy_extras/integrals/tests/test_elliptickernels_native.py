"""Regression tests of sympy-extras#53: the complete elliptic integrals as
kernels (:mod:`sympy_extras.integrals.elliptickernels`) and the elliptic
integrals with a real parameter which came back unevaluated. The values
are compared with mpmath's quadrature, the classical ones with
Byrd–Friedman 610-611 and Gradshteyn–Ryzhik 6.141-6.148."""
from __future__ import annotations

from typing import Callable, Mapping, Optional, Sequence

import mpmath

from sympy_extras._timeout import clock, remaining_time
from sympy_extras.core import Catalan, I, Integer, Rational, Symbol, oo, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.function import diff
from sympy_extras.core.logic import Boolean, true
from sympy_extras.core.numbers import nan, zoo
from sympy_extras.core.relational import Eq, eq
from sympy_extras.functions import Piecewise, cos, elliptic_e, elliptic_k, exp_polar, sin
from sympy_extras.functions.elementary.piecewise import ExprCondPair
from sympy_extras.functions.special.hyper import hyper
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import _parameter_cases, _with_principal_forms, definite_integral
from sympy_extras.integrals.elliptic import cosine_substitution, elliptic_integral
from sympy_extras.integrals.elliptickernels import beta_weight_integral, kernel_antiderivative, kernel_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.settings import settings

t = Symbol('t')
a = Symbol('a', real=True)

_Kernel = Callable[[mpmath.mpf, mpmath.mpf], mpmath.mpc]


def _float(point: Rational) -> mpmath.mpf:
    return mpmath.mpf(point.p) / point.q


def _number(e: Expr) -> complex:
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def _value_at(value: Expr, point: Rational) -> Optional[complex]:
    at = value.subs(a, point)
    assert not isinstance(at, Piecewise), (value, point)
    if at.has(Integral, oo, -oo, nan, zoo):
        return None
    return _number(at)


def _check(value: Expr, g: _Kernel, nodes: Callable[[mpmath.mpf], Sequence[mpmath.mpf]],
           finite: Sequence[Rational], missing: Sequence[Rational] = ()) -> None:
    for point in finite:
        c = _float(point)
        expected = complex(mpmath.quad(lambda u: g(u, c), list(nodes(c))))
        found = _value_at(value, point)
        assert found is not None, (value, point)
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (value, point, found, expected)
    for point in missing:
        assert _value_at(value, point) is None, (value, point)


def _points(*numbers: tuple[int, int]) -> list[Rational]:
    return [Rational(n, d) for n, d in numbers]


def test_kernel_antiderivatives() -> None:
    # #53: p(t)*K(c*t) + q(t)*E(c*t) has the antiderivative A*K + B*E
    for f in (elliptic_k(t), elliptic_e(t), t * elliptic_k(t), t**3 * elliptic_e(t) - 2 * elliptic_k(t),
              (t**2 + 1) * elliptic_k(a * t), elliptic_e(-3 * t) + t * elliptic_k(-3 * t)):
        F = kernel_antiderivative(f, t)
        assert F is not None, f
        difference = diff(F, t) - f
        for values in ({t: Rational(1, 3), a: Rational(5, 7)}, {t: Rational(-7, 3), a: Rational(1, 5)}):
            assert abs(_number(difference.subs(values))) < 1e-25, (f, values)
    # Byrd–Friedman 610.00, 611.00
    assert kernel_antiderivative(elliptic_k(t), t) == (2 * t - 2) * elliptic_k(t) + 2 * elliptic_e(t)
    assert kernel_antiderivative(elliptic_e(t), t) == (2 * t / 3 - Rational(2, 3)) * elliptic_k(t) \
        + (2 * t / 3 + Rational(2, 3)) * elliptic_e(t)
    # other shapes
    assert kernel_antiderivative(elliptic_k(t) / t, t) is None
    assert kernel_antiderivative(elliptic_k(t**2), t) is None
    assert kernel_antiderivative(elliptic_k(t) * elliptic_e(t), t) is None
    assert kernel_antiderivative(elliptic_k(t) + elliptic_e(2 * t), t) is None


def test_kernel_integrals() -> None:
    # #53: Integral(t*elliptic_k(t), (t, 0, 1)) came back unevaluated
    zero, one = Integer(0), Integer(1)
    assert kernel_integral(elliptic_k(t), t, zero, one) == 2
    assert kernel_integral(elliptic_e(t), t, zero, one) == Rational(4, 3)
    assert kernel_integral(t * elliptic_k(t), t, zero, one) == Rational(10, 9)
    for f, kernel in ((t**2 * elliptic_k(t), lambda u: u * u * mpmath.ellipk(u)),
                      (t * elliptic_e(t) - elliptic_k(t), lambda u: u * mpmath.ellipe(u) - mpmath.ellipk(u))):
        for lower, upper in ((zero, one), (Integer(-2), Rational(1, 2)), (Rational(1, 4), Rational(3, 4))):
            found = kernel_integral(f, t, lower, upper)
            assert found is not None
            expected = complex(mpmath.quad(kernel, [_float(lower), _float(upper)]))
            assert abs(_number(found) - expected) < 1e-10, (f, lower, upper)
    assert kernel_integral(elliptic_k(t), t, zero, oo) is None
    assert kernel_integral(elliptic_k(t) / t, t, zero, one) is None
    assert definite_integral(t * elliptic_k(t), (t, 0, 1)) == Rational(10, 9)
    assert definite_integral(elliptic_k(t), (t, 0, 1)) == 2


def test_kernel_with_a_parameter() -> None:
    # #53: Integral(elliptic_k(a*t), (t, 0, 1)) came back unevaluated; the
    # antiderivative is continuous across a*t = 1, the singularity of K,
    # beyond which K is that of the principal branch (complex)
    value = definite_integral(elliptic_k(a * t), (t, 0, 1))
    _check(value, lambda u, c: mpmath.ellipk(c * u),
           lambda c: [0, 1 / c, 1] if c > 1 else [0, 1],
           _points((1, 2), (-3, 1), (9, 10), (1, 1), (0, 1), (2, 1), (5, 1), (-1, 4)))
    found = _value_at(value, Integer(1))
    assert found is not None and abs(found - 2) < 1e-12


def test_beta_weights() -> None:
    # #53: Integral(elliptic_e(t)/sqrt(1 - t), (t, 0, 1)) came back unevaluated
    zero, one = Integer(0), Integer(1)
    assert beta_weight_integral(elliptic_e(t) / sqrt(1 - t), t, zero, one) == pi**2 / 4
    assert beta_weight_integral(elliptic_k(t) / sqrt(1 - t), t, zero, one) == pi**2 / 2
    assert definite_integral(elliptic_e(t) / sqrt(1 - t), (t, 0, 1)) == pi**2 / 4
    found = beta_weight_integral(3 * t * elliptic_e(t), t, zero, one)
    assert found is not None
    assert abs(_number(found) - complex(mpmath.quad(lambda u: 3 * u * mpmath.ellipe(u), [0, 1]))) < 1e-12
    # the series at one is a G-function value since the summation round:
    # 4*Catalan, which is 2*Integral(elliptic_k(k**2), (k, 0, 1)) = 2*(2*Catalan)
    assert beta_weight_integral(elliptic_k(t) / sqrt(t), t, zero, one) == 4 * Catalan
    # another range, another kernel
    assert beta_weight_integral(elliptic_e(t) / sqrt(1 - t), t, zero, Rational(1, 2)) is None
    assert beta_weight_integral(elliptic_e(2 * t) / sqrt(1 - t), t, zero, one) is None
    # the closed form of hyper((1/2, 1/2, 3), (1, 4), 1) which hyperexpand
    # writes divides by zero: refused, the polynomial route has the value
    assert beta_weight_integral(t**2 * elliptic_k(t), t, zero, one) is None
    assert kernel_integral(t**2 * elliptic_k(t), t, zero, one) == Rational(178, 225)


def test_legendre_form_with_a_parameter() -> None:
    # #53: Integral(1/sqrt((1 - t**2)*(1 - a*t**2)), (t, 0, 1)) came back
    # unevaluated for a real a: elliptic_k(a) for 0 < a < 1, where the
    # roots are ordered by the relations of the cell of the parameter
    value = definite_integral(1 / sqrt((1 - t**2) * (1 - a * t**2)), (t, 0, 1))
    _check(value, lambda u, c: 1 / mpmath.sqrt((1 - u * u) * (1 - c * u * u)),
           lambda c: [0, 1 / mpmath.sqrt(c), 1] if c > 1 else [0, 1],
           _points((1, 2), (1, 4), (9, 10), (-1, 1), (-5, 1), (0, 1), (3, 1)))
    found = _value_at(value, Rational(1, 2))
    assert found is not None and abs(found - complex(mpmath.ellipk(mpmath.mpf(1) / 2))) < 1e-12


def test_binomial_radicands_with_a_parameter() -> None:
    # #53: Integral(1/sqrt(t**3 - a), (t, 1, oo)) was 2*hyper((1/6, 1/2),
    # (7/6,), a*exp_polar(2*I*pi)) under Abs(arg(a) + pi) < pi when the
    # time of the cells was short: that value is the integral for
    # 0 < a < 1 only, its projection to the principal sheet in every cell
    polar = 2 * hyper((Rational(1, 6), Rational(1, 2)), (Rational(7, 6),), a * exp_polar(2 * I * pi))
    principal = 2 * hyper((Rational(1, 6), Rational(1, 2)), (Rational(7, 6),), a)
    assert _with_principal_forms([polar, principal, a]) == [principal, polar, a]
    line = _parameter_cases(1 / sqrt(t**3 - a), t, Integer(1), oo, None)
    assert line is not None and line.line.cuts == [Integer(0), Integer(1)]
    line.classify()
    intervals = [state for state in line.states if state.cell.point is None]
    assert len(intervals) == 3 and all(state.divergent is False for state in intervals)
    assert all(line.agrees(state, principal) for state in intervals)
    assert [line.agrees(state, polar) for state in intervals] == [False, True, False]
    for point in _points((-3, 1), (-1, 2), (1, 2), (3, 1)):
        c = _float(point)
        nodes = [1, mpmath.cbrt(c), mpmath.cbrt(c) + 10, mpmath.inf] if c > 1 else [1, 11, mpmath.inf]
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - c), nodes))
        assert abs(_number(principal.subs(a, point)) - expected) < 1e-7 * (1 + abs(expected)), point


def test_cosine_under_a_root() -> None:
    # #53: Integral(1/sqrt(a - cos(t)), (t, 0, pi)) came back unevaluated:
    # at the half angle it is 2*K(-2/(a - 1))/sqrt(a - 1) for a > 1
    # (for a <= 1 the radicand is not positive on the whole range: the
    # cases are those of the algebraic integral in u = cos(t). It came
    # back unevaluated there: for -1 < a < 1 the radicand changes its
    # sign at acos(a) and the value is sqrt(2)*K((1 + a)/2) -
    # sqrt(2)*I*K((1 - a)/2), the real part being the integral over the
    # part of the range where the radicand is positive; for a < -1 it is
    # negative everywhere; at a = 1 and a = -1 the integral diverges, to
    # oo and to -oo*I)
    value = definite_integral(1 / sqrt(a - cos(t)), (t, 0, pi))
    _check(value, lambda u, c: 1 / mpmath.sqrt(c - mpmath.cos(u)),
           lambda c: [0, mpmath.acos(c), mpmath.pi] if abs(c) < 1 else [0, mpmath.pi],
           _points((2, 1), (11, 10), (5, 1), (17, 1), (9, 10), (1, 2), (0, 1), (-1, 3), (-9, 10), (-11, 10), (-7, 1)),
           _points((1, 1), (-1, 1)))
    assert value.subs(a, 1) == oo and value.subs(a, -1) == -oo * I
    for point in _points((1, 2), (-1, 3)):
        c = _float(point)
        found_ = _value_at(value, point)
        assert found_ is not None
        expected = complex(mpmath.sqrt(2) * mpmath.ellipk((1 + c) / 2), -mpmath.sqrt(2) * mpmath.ellipk((1 - c) / 2))
        assert abs(found_ - expected) < 1e-12
        # the real part: the integral where the radicand is positive
        positive = mpmath.quad(lambda u: 1 / mpmath.sqrt(c - mpmath.cos(u)), [mpmath.acos(c), mpmath.pi])
        assert abs(found_.real - positive) < 1e-7
    found = elliptic_integral(1 / sqrt(a - cos(t)), t, 0, pi)
    assert found is not None and found.condition == (a - 1 > 0)
    assert found.value == 2 * elliptic_k(-2 / (a - 1)) / sqrt(a - 1)
    assert elliptic_integral(1 / sqrt(a - cos(t)), t, 0, pi, [a < 0]) is None


def _elliptic_number(f: Expr, lower: Expr, upper: Expr, assumptions: Sequence[Boolean],
                     values: Mapping[Basic, Basic]) -> complex:
    found = elliptic_integral(f, t, lower, upper, list(assumptions))
    assert found is not None and found.condition is true, (f, lower, upper)
    return _number(as_expr(found.value.subs(values)))


def test_radicand_which_changes_its_sign() -> None:
    # #53: a range on which the radicand is negative or changes its sign
    # had no reduction (Integral(1/sqrt(t**3 - 8), (t, 0, 3)) came back
    # unevaluated): cut at the real roots, the principal root of a
    # negative radicand being I times the root of its opposite
    r = Symbol('r', positive=True)
    cases: list[tuple[Expr, Expr, Expr, Callable[[mpmath.mpf], mpmath.mpc], list[float]]] = [
        (1 / sqrt(t**3 - 8), Integer(0), Integer(1), lambda u: 1 / mpmath.sqrt(u**3 - 8), [0, 1]),
        (1 / sqrt(t**3 - 8), Integer(0), Integer(3), lambda u: 1 / mpmath.sqrt(u**3 - 8), [0, 2, 3]),
        (1 / sqrt(t**3 - 8), Integer(1), oo, lambda u: 1 / mpmath.sqrt(u**3 - 8), [1, 2, 12, mpmath.inf]),
        (sqrt(t**3 - 8), Integer(0), Integer(3), lambda u: mpmath.sqrt(u**3 - 8), [0, 2, 3]),
        (1 / sqrt(t * (t - 1) * (t - 2)), Rational(1, 2), Integer(3),
         lambda u: 1 / mpmath.sqrt(u * (u - 1) * (u - 2)), [0.5, 1, 2, 3]),
        (1 / sqrt(t * (t - 1) * (t - 2)), Rational(5, 4), Rational(7, 4),
         lambda u: 1 / mpmath.sqrt(u * (u - 1) * (u - 2)), [1.25, 1.75]),
        # two roots of negative numbers: I**2
        (1 / (sqrt(t - 1) * sqrt(t**2 - 4)), Integer(0), Integer(3),
         lambda u: 1 / (mpmath.sqrt(u - 1) * mpmath.sqrt(u * u - 4)), [0, 1, 2, 3])]
    for f, lower, upper, kernel, nodes in cases:
        expected = complex(mpmath.quad(kernel, nodes))
        found = _elliptic_number(f, lower, upper, [], {})
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (f, lower, upper, found, expected)
    # a root in a parameter, placed by the assumptions
    for assumptions, c, nodes in (([r > 2, r < 3], Rational(5, 2), [2.0, 2.5, 3.0]), ([r > 3], Integer(4), [2.0, 3.0])):
        number = _float(c)
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - number**3), nodes))
        found = _elliptic_number(1 / sqrt(t**3 - r**3), Integer(2), Integer(3), assumptions, {r: c})
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (assumptions, found, expected)
    # the root is not placed against the range: no value
    assert elliptic_integral(1 / sqrt(t**3 - r**3), t, 2, 3) is None


def test_cubic_with_a_complex_pair_and_symbolic_ends() -> None:
    # #53: Byrd–Friedman 240.00 and 241.00 with an end (or the real root)
    # in a parameter had no value, the side of the middle of the cosine
    # map on which the end lies being undecided (Integral(1/sqrt(t**3 -
    # 1), (t, c, oo)) with c > 1 came back unevaluated): one form with
    # the amplitude acos(...) in (0, pi)
    c = Symbol('c', real=True)
    r = Symbol('r', positive=True)
    for at in (Rational(3, 2), Integer(5)):
        number = _float(at)
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - 1), [number, number + 10, mpmath.inf]))
        found = _elliptic_number(1 / sqrt(t**3 - 1), c, oo, [c > 1], {c: at})
        assert abs(found - expected) < 1e-7, (at, found, expected)
    expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - 1), [2, 7]))
    assert abs(_elliptic_number(1 / sqrt(t**3 - 1), Integer(2), c, [c > 2], {c: Integer(7)}) - expected) < 1e-9
    for at in (Rational(2, 3), Rational(3, 2)):
        number = _float(at)
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - number**3), [2, 3]))
        found = _elliptic_number(1 / sqrt(t**3 - r**3), Integer(2), Integer(3), [r < 2], {r: at})
        assert abs(found - expected) < 1e-9, (at, found, expected)
    expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 + 8), [2, 3]))
    assert abs(_elliptic_number(1 / sqrt(t**3 + r**3), Integer(2), Integer(3), [], {r: Integer(2)}) - expected) < 1e-9


def test_cosine_substitution() -> None:
    # #53: a function of cos(x) under a root whose radicand is not
    # positive on the range (Integral(1/sqrt(1/2 - cos(t)), (t, 0, pi))
    # came back unevaluated)
    assert cosine_substitution(sin(t) / sqrt(2 - cos(t)), t, Integer(0), pi) is None
    assert cosine_substitution(1 / sqrt(2 - cos(t)), t, Integer(0), 2 * pi) is None
    assert cosine_substitution(1 / sqrt(2 - cos(t)), t, Integer(-1), Integer(1)) is None
    for number in (Rational(1, 2), Rational(-1, 3), Integer(-3), Rational(9, 10)):
        c = _float(number)
        nodes = [0, mpmath.acos(c), mpmath.pi] if abs(c) < 1 else [0, mpmath.pi]
        for f, kernel in ((1 / sqrt(number - cos(t)), lambda u: 1 / mpmath.sqrt(c - mpmath.cos(u))),
                          (sqrt(number - cos(t)), lambda u: mpmath.sqrt(c - mpmath.cos(u)))):
            expected = complex(mpmath.quad(kernel, nodes))
            found = _elliptic_number(f, Integer(0), pi, [], {})
            assert abs(found - expected) < 1e-6 * (1 + abs(expected)), (f, found, expected)
    c = mpmath.mpf(1) / 4
    for lower, upper, nodes in ((pi / 3, pi, [mpmath.pi / 3, mpmath.acos(c), mpmath.pi]),
                                (Integer(0), pi / 2, [0, mpmath.acos(c), mpmath.pi / 2])):
        expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(c - mpmath.cos(u)), nodes))
        found = _elliptic_number(1 / sqrt(Rational(1, 4) - cos(t)), lower, upper, [], {})
        assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (lower, upper, found, expected)


def test_binomial_cubic_at_its_real_cube_root() -> None:
    # #53: Integral(1/sqrt(t**3 - a), (t, 2, 3)) came back unevaluated
    # for a < 27 (but at the cuts), t**3 - a having no factor over the
    # rational functions of a: in each cell of the line the real root is
    # the cube root of a positive number, with a complex pair
    line = _parameter_cases(1 / sqrt(t**3 - a), t, Integer(2), Integer(3), None)
    assert line is not None and line.line.cuts == [Integer(0), Integer(8), Integer(27)]
    line.classify()
    intervals = [state for state in line.states if state.cell.point is None]
    assert len(intervals) == 4 and all(state.divergent is False for state in intervals)
    for state in intervals:
        candidates = list(line._cube_root_candidates(state))
        assert len(candidates) == 1, state.cell
        assert line.agrees(state, candidates[0]), state.cell
        for point in state.cell.samples[:2]:
            number = _float(point)
            root = mpmath.cbrt(number) if number > 0 else -mpmath.cbrt(-number)
            nodes = [2, root, 3] if 2 < root < 3 else [2, 3]
            expected = complex(mpmath.quad(lambda u: 1 / mpmath.sqrt(u**3 - number), nodes))
            found = _number(candidates[0].subs(a, point))
            assert abs(found - expected) < 1e-7 * (1 + abs(expected)), (point, found, expected)
    # another binomial: the cells of 2*t**3 - 3*a + 1 over (0, 2), in r**3 = +-(3*a - 1)/2
    line = _parameter_cases(1 / sqrt(2 * t**3 - 3 * a + 1), t, Integer(0), Integer(2), None)
    assert line is not None and line.line.cuts == [Rational(1, 3), Rational(17, 3)]
    line.classify()
    for state in line.states:
        if state.cell.point is not None:
            continue
        candidates = list(line._cube_root_candidates(state))
        assert len(candidates) == 1 and line.agrees(state, candidates[0]), state.cell


def test_whole_line_methods_beside_a_binomial_cubic_get_an_eighth_of_the_limit() -> None:
    # the bug: Integral(1/sqrt(t**3 - a), (t, 1, oo)) and Integral(t/
    # sqrt(t**3 - a), (t, 2, 3)) took forty seconds of a time limit of
    # thirty: the methods on the whole line ran for half of the limit
    # before the reduction at the real cube root, which has every cell
    # they leave, and gave nothing
    assert settings.timeout is not None
    for f, lower, upper in ((1 / sqrt(t**3 - a), Integer(1), oo), (t / sqrt(t**3 - a), Integer(2), Integer(3))):
        line = _parameter_cases(f, t, lower, upper, None)
        assert line is not None and not line._legendre_first() and len(line._binomial_cubics()) == 1
        allowed: list[Optional[float]] = []

        def generic() -> Optional[ConditionalValue]:
            allowed.append(remaining_time())
            return None

        completed = line.complete(generic)
        assert completed is not None
        assert len(allowed) == 1 and allowed[0] is not None and allowed[0] <= settings.timeout / 8 + 0.01, allowed
        # (every cell has its value without them)
        assert all(state.value is not None for state in line.states if state.cell.point is None)
    # a cubic which is not a binomial, or no square root: their own limit, as before
    for g in (1 / sqrt(t**3 + t - a), 1 / (t**3 - a)):
        other = _parameter_cases(g, t, Integer(1), oo, None)
        assert other is not None and not (other._has_half_powers() and other._binomial_cubics())


def test_monomial_times_cube_root_radicand_within_the_time_limit() -> None:
    # Integral(t/sqrt(t**3 - a), (t, 2, 3)): the cases of the whole line
    # of a, each cut a case of its own, within the time limit (the bug:
    # thirty-seven to forty-two seconds of thirty)
    assert settings.timeout is not None
    started = clock()
    value = definite_integral(t / sqrt(t**3 - a), (t, 2, 3))
    assert (clock() - started) / settings.time_scale <= settings.timeout, clock() - started
    assert isinstance(value, Piecewise)
    # (the cases cover the line: the last one has no condition, and no
    # unevaluated integral, which no real a reaches, follows them)
    conditions = [pair.cond for pair in value.args if isinstance(pair, ExprCondPair)]
    cells = {a < 0, eq(a, 0), (a > 0) & (a < 8), eq(a, 8), (a > 8) & (a < 27), eq(a, 27), a > 27}
    assert conditions[-1] is true and len(cells - set(conditions)) == 1, conditions
    assert not value.has(Integral)
    # (and the isolated points at which the value of a cell is 0/0, each
    # a case with its own value)
    for point in set(conditions[:-1]) - cells:
        assert isinstance(point, Eq) and point.lhs == a, point
        number = numeric_value(point.rhs, 100)
        found = numeric_value(value.subs(a, point.rhs), 100)
        assert number is not None and found is not None, point
        c = mpmath.mpf(mpmath.re(number))
        root = mpmath.cbrt(c) if c > 0 else mpmath.mpf(0)
        marks = [mpmath.mpf(2)] + ([root] if 2 < root < 3 else []) + [mpmath.mpf(3)]
        expected = complex(mpmath.quad(lambda u: u / mpmath.sqrt(mpmath.mpc(u**3 - c)), marks))
        assert abs(complex(found) - expected) < 1e-7, (point, found, expected)

    def nodes(c: mpmath.mpf) -> list[mpmath.mpf]:
        root = mpmath.cbrt(c) if c > 0 else mpmath.mpf(0)
        return [mpmath.mpf(2), root, mpmath.mpf(3)] if 2 < root < 3 else [mpmath.mpf(2), mpmath.mpf(3)]

    _check(value, lambda u, c: u / mpmath.sqrt(mpmath.mpc(u**3 - c)), nodes,
           _points((-30, 1), (-1, 1), (-1, 10), (0, 1), (1, 10), (1, 1), (79, 10), (8, 1), (81, 10), (20, 1),
                   (269, 10), (27, 1), (271, 10), (40, 1), (500, 1)))


def test_cube_root_radicand_over_the_half_line() -> None:
    # #53: the cases of Integral(1/sqrt(t**3 - a), (t, 1, oo)) on the
    # whole line of a real a (fixed in 872cdb4 with a test of the cells
    # only; under a short time limit it came back as 2*hyper((1/6, 1/2),
    # (7/6,), a*exp_polar(2*I*pi)) under Abs(arg(a) + pi) < pi, which no
    # real a satisfies): real for a <= 1, complex for a > 1, where the
    # radicand is negative below the cube root of a, with 2 at a = 0 and
    # sqrt(pi)*gamma(1/6)/(3*gamma(2/3)) at a = 1
    started = clock()
    value = definite_integral(1 / sqrt(t**3 - a), (t, 1, oo))
    # (the bug: forty seconds of a time limit of thirty, fifteen of them
    # in the methods on the whole line, which have nothing for it, and
    # eleven in the simplifications of the cases one after the other)
    assert settings.timeout is not None
    assert (clock() - started) / settings.time_scale <= settings.timeout, clock() - started
    assert isinstance(value, Piecewise)
    # (a > 1, the last of the cases which cover the line)
    assert [pair.cond for pair in value.args if isinstance(pair, ExprCondPair)] \
        == [a < 0, eq(a, 0), (a <= 1) & (a > 0), true]
    assert not value.has(Integral)

    def nodes(c: mpmath.mpf) -> list[mpmath.mpf]:
        root = mpmath.cbrt(c) if c > 1 else mpmath.mpf(1)
        return [mpmath.mpf(1), root, root + 10, mpmath.inf] if c > 1 else [mpmath.mpf(1), mpmath.mpf(11), mpmath.inf]

    _check(value, lambda u, c: 1 / mpmath.sqrt(u**3 - c), nodes,
           _points((-5, 1), (-1, 1), (-1, 10), (0, 1), (1, 10), (1, 2), (9, 10), (1, 1), (11, 10), (3, 1), (30, 1)))
    found = _value_at(value, Integer(1))
    assert found is not None
    assert abs(found - complex(mpmath.sqrt(mpmath.pi) * mpmath.gamma(mpmath.mpf(1) / 6)
                               / (3 * mpmath.gamma(mpmath.mpf(2) / 3)))) < 1e-9
    found = _value_at(value, Integer(0))
    assert found is not None and abs(found - 2) < 1e-12
    # Integral(1/sqrt(t**3 + a), (t, 0, oo)) for a < 0 came back
    # unevaluated: the cell by the cube root, complex below it
    line = _parameter_cases(1 / sqrt(t**3 + a), t, Integer(0), oo, None)
    assert line is not None and line.line.cuts == [Integer(0)]
    line.classify()
    assert [state.divergent for state in line.states] == [False, True, False]
    candidates = list(line._cube_root_candidates(line.states[0]))
    assert len(candidates) == 1 and line.agrees(line.states[0], candidates[0])
    # at a = 0 the integral of t**(-3/2) diverges to oo
    assert line._signed_divergence(Integer(0)) == oo
