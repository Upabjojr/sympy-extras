"""Tests of the native definite integration driver on core objects: the
values against hand computations and mpmath's quadrature, the
unevaluated Integral node, the numerical evaluation of integrands, the
helpers which replaced SymPy's ``Poly``, ``singularities`` and
``lambdify``."""
from __future__ import annotations

import math

import mpmath

from sympy_extras._timeout import clock
from sympy_extras.core import Integer, Rational, I, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.evalf import numeric_value, to_float
from sympy_extras.core.logic import Boolean, and_, not_
from sympy_extras.core.relational import eq
from sympy_extras.functions import Piecewise, abs_, asin, atan, cos, exp, gamma, log, sin
from sympy_extras.functions.elementary.integers import ceiling, floor, frac
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.definite import (DefiniteIntegrator, _coefficients, _Integrator, _numeric_function, _pairs, _quadrature,
                                             _singular_points, conditional_integral, definite_integral,
                                             verify_numerically)
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.settings import configure, settings

x, k, c, y = Symbol('x'), Symbol('k'), Symbol('c'), Symbol('y')
a = Symbol('a', positive=True)


def _number(e: Expr) -> complex:
    value = numeric_value(e, 80)
    assert value is not None, e
    return complex(value)


def test_values_against_hand_computations() -> None:
    # Gradshteyn-Ryzhik 3.241.2 (Euler's reflection), 3.893.1, the
    # Gaussian integral, Euler's gamma integral and Frullani-free
    # elementary ones computed by hand
    assert definite_integral(x**k / (x + 3), (x, 0, oo), (k > -1) & (k < 0)) == -3**k * pi / sin(pi * k)
    assert definite_integral(exp(-a * x) * cos(k * x), (x, 0, oo), k > 0) == a / (a**2 + k**2)
    assert definite_integral(exp(-x**2), (x, -oo, oo)) == sqrt(pi)
    assert definite_integral(exp(-x) * x**k, (x, 0, oo), k > -1) == gamma(k + 1)
    assert definite_integral(x**2, (x, 0, 1)) == Rational(1, 3)
    assert definite_integral(abs_(x - 1), (x, 0, 3)) == Rational(5, 2)
    assert definite_integral(1 / (x**2 + c**2), (x, 0, oo), c > 0) == pi / (2 * c)
    # swapped bounds, an empty range, a constant over an infinite range
    assert definite_integral(exp(-x), (x, oo, 0)) == -1
    assert definite_integral(exp(-x), (x, 2, 2)) == 0
    assert definite_integral(Integer(3), (x, 0, oo)) == oo


def test_values_against_quadrature() -> None:
    cases: list[tuple[Expr, int, Expr]] = [(log(1 + x) / (1 + x**2), 0, Integer(1)), (atan(x) / (x * (1 + x**2)), 0, oo),
             (sqrt(x) * sqrt(2 - x), 0, Integer(2)), (log(x)**2 / (1 + x**2), 0, oo)]
    for f, lower, upper in cases:
        value = definite_integral(f, (x, lower, upper))
        assert not is_unevaluated(value), f
        g = _numeric_function(f, x)
        with mpmath.workdps(30):
            hi = mpmath.inf if upper == oo else mpmath.mpf(to_float(upper))
            expected = complex(mpmath.quad(lambda u: g(mpmath.mpc(u)), [lower, 1, hi] if hi != 1 else [lower, hi]))
        assert abs(_number(value) - expected) < 1e-15, (f, value)


def test_divergence_and_conditions() -> None:
    assert definite_integral(1 / x, (x, 0, 1)) == oo
    assert definite_integral(sin(x) / x, (x, 0, oo)) == pi / 2
    found = conditional_integral(exp(-a * x), x, Integer(0), oo)
    assert found == ConditionalValue(1 / a)
    # the condition comes from the Mellin strips: -1 < k < 0
    value = definite_integral(x**k / (x + 3), (x, 0, oo))
    assert isinstance(value, Piecewise)
    assert is_unevaluated(value.args[-1].expr)


def test_unevaluated_integral_node() -> None:
    node = Integral(exp(-y * x**2), x, Integer(0), oo)
    assert str(node) == 'Integral(exp(-x**2*y), (x, 0, oo))'
    assert node.free_symbols == {y}
    assert node.subs(x, 2) == node
    assert node.subs(y, 2) == Integral(exp(-2 * x**2), x, Integer(0), oo)
    assert node.diff(x) == 0
    # Leibniz's rule in a bound
    F = Integral(exp(x), x, Integer(0), y)
    assert F.diff(y) == exp(y)
    assert is_unevaluated(1 + node) and not is_unevaluated(x)
    assert node.doit() == sqrt(pi) / (2 * sqrt(y)) or is_unevaluated(node.doit())


def test_numeric_function_of_piecewise() -> None:
    g = _numeric_function(Piecewise((x**2, x < 1), (2 - x, True)), x)
    assert abs(complex(g(mpmath.mpc(0.5))) - 0.25) < 1e-15
    assert abs(complex(g(mpmath.mpc(1.5))) - 0.5) < 1e-15
    # a real power of a negative base takes the principal branch
    h = _numeric_function(x**Rational(1, 3), x)
    assert abs(complex(h(mpmath.mpc(-8))) - (1 + 1.7320508075688772j)) < 1e-12


def test_quadrature() -> None:
    found = _quadrature(abs_(x - Rational(1, 2)), x, Integer(0), Integer(1), [Rational(1, 2)])
    assert found is not None and abs(found - 0.25) < 1e-12
    # a segment of the complex plane through a branch point
    z = Symbol('z')
    found = _quadrature(Integer(2)**log(z), z, -I, I)
    with mpmath.workdps(20):
        segment = mpmath.quad(lambda u: mpmath.power(2, mpmath.log(-1j + 2j * u)) * 2j, [0, 0.5, 1])
    assert found is not None and abs(found - complex(segment)) < 1e-12
    # a pole inside the range: not trusted
    assert _quadrature(1 / (x - Rational(1, 3))**2, x, Integer(0), Integer(1)) is None


def test_verify_numerically() -> None:
    assert verify_numerically(1 / a, exp(-a * x), x, Integer(0), oo) is True
    assert verify_numerically(2 / a, exp(-a * x), x, Integer(0), oo) is False
    # the branch at an isolated value is checked at its point
    value = Piecewise((Integer(2), eq(y, 1)), ((y**2 - 1) / log(y), True))
    assert verify_numerically(value, y**x, x, Integer(0), Integer(2), y > 0) is True
    wrong = Piecewise((Integer(3), eq(y, 1)), ((y**2 - 1) / log(y), True))
    assert verify_numerically(wrong, y**x, x, Integer(0), Integer(2), y > 0) is False


def test_coefficients_with_irrational_coefficients() -> None:
    # the typed Poly refuses sqrt(2) and pi as coefficients
    assert _coefficients(sqrt(2) * x**2 + a * x + pi, x) == [pi, a, sqrt(2)]
    assert _coefficients(sin(x) + 1, x) is None
    assert _coefficients(Integer(3), x) == [Integer(3)]


def test_singular_points() -> None:
    assert _singular_points(1 / x, x, c, y) == [Integer(0)]
    # no point of a range the facts of the bounds exclude
    assert _singular_points(1 / x, x, a, a + 1) == []
    # a zero against symbolic bounds, which the solver leaves as a
    # ConditionSet under the bounds, from the whole real line
    assert _singular_points(1 / (x - c), x, Integer(0), Integer(1)) == [c]
    # the complex cube roots of x**3 - c**3 are dropped
    assert _singular_points(1 / (x**3 - c**3), x, Integer(0), Integer(1)) == [c]
    assert _singular_points(1 / sin(x), x, Integer(1), Integer(7)) == [pi, 2 * pi]


def test_real_candidates_of_the_solution_sets_over_the_reals() -> None:
    # the solver over the reals answers Union({c}, Intersection({c*(-1/2 - sqrt(3)*I/2), ...}, Reals)) for
    # x**3 = c**3 and ConditionSet(x, a >= 0, {-sqrt(a), sqrt(a)}) for x**2 = a since it asks whether a
    # solution with parameters is real: the integrals read finite sets only and found no singular points
    from sympy_extras.assumptions.solve import solve
    from sympy_extras.integrals.antiderivative import real_candidates, singularities
    from sympy_extras.sets import Reals
    # (the solver answers {c} now: the complex cube roots are real at c = 0 only, where they are c; the
    # list is that of the finite set, one element)
    assert real_candidates(solve(x**3 - c**3, x, None, domain=Reals), x) == [c]
    # the candidates under conditions on the parameters, of the statements on the unknown too: these were
    # ConditionSet(x, (x > 0) & (x < 1), {c}) with a domain given, and are under (c > 0) & (c < 1) now
    from sympy_extras.sets.conditionset import ConditionSet
    under_bounds = solve(x - c, x, [x > 0, x < 1], domain=Reals)
    assert isinstance(under_bounds, ConditionSet) and x not in under_bounds.condition.free_symbols
    assert real_candidates(under_bounds, x) == [c]
    assert real_candidates(ConditionSet(x, c > 0, ConditionSet(x, c < 1, under_bounds.base_set)), x) == [c]
    from sympy_extras.integrals.definite import _candidate_points
    assert _candidate_points(under_bounds, x, Integer(0), Integer(1)) == [c]
    both = solve((x - c) * (x - 2 * c), x, [x > 0, x < 1], domain=Reals)
    listed = _candidate_points(both, x, Integer(0), Integer(1))
    assert listed is not None and set(listed) == {c, 2 * c}
    assert real_candidates(solve(x**2 - c, x, None, domain=Reals), x) == [-sqrt(c), sqrt(c)]
    assert real_candidates(solve(x**2 - 4, x, None, domain=Reals), x) == [Integer(-2), Integer(2)]
    assert real_candidates(Reals, x) is None
    assert singularities(1 / (x**3 - c**3), x, None) is not None


def test_definite_integrator_of_parametric() -> None:
    integrator = DefiniteIntegrator(None)
    assert integrator.integrate(exp(-a * x), x, Integer(0), oo, 0) == ConditionalValue(1 / a)
    assert integrator.verify(1 / a, exp(-a * x), x, Integer(0), oo) is True


def test_without_numerical_checks() -> None:
    with configure(numerical_checks=False):
        assert definite_integral(exp(-x**2), (x, -oo, oo)) == sqrt(pi)


def test_beta_integrals_by_the_arcsine_substitution() -> None:
    # the regression of the port: sin(asin(sqrt(u))) stays unevaluated on
    # the core, and the Beta integrals of the quarter periods were lost
    # (Maxima's rtest_integrate 876, sin(x)**(1/3)*cos(x)**(1/3) over a
    # period, left unevaluated; the value is the old one, checked by
    # quadrature)
    f = sin(x)**Rational(1, 3) * cos(x)**Rational(1, 3)
    assert definite_integral(f, (x, 0, pi / 2)) == gamma(Rational(2, 3))**2 / (2 * gamma(Rational(4, 3)))
    value = definite_integral(f, (x, 0, 2 * pi))
    assert not is_unevaluated(value)
    assert abs(_number(value) - (1.5400426634543828858 + 2.6674321389266885873j)) < 1e-15


def test_quadrature_through_a_logarithmic_endpoint() -> None:
    # the regression of the port: log(cos(x) + 1) is log(0) at x = pi,
    # where the numerical rule of the node gives nothing; the quadrature
    # takes the node as one at an end (as lambdify's -inf did) instead of
    # giving up, and the value -pi*log(2) checks again
    found = _quadrature(log(cos(x) + 1), x, Integer(0), pi)
    assert found is not None and abs(found - _number(-pi * log(2))) < 1e-10
    assert verify_numerically(-pi * log(2), log(cos(x) + 1), x, Integer(0), pi) is True
    u = Symbol('u')
    found = _quadrature(u**2 * Integral(Integer(1), x, Integer(0), u), u, Integer(0), Integer(1))
    assert found is not None and abs(found - 0.25) < 1e-12


def test_samples_at_quadratic_roots_in_radicals() -> None:
    # the regression of the port: the sample a = IndexedRoot(a**2 - 3, a, 0)
    # left the hidden zero sqrt(3 - a**2) unproved, the check gave nothing
    # and the area of the parameter cell stayed unevaluated (the old
    # samples were SymPy's CRootOf, written -sqrt(3))
    b = Symbol('b')
    value = -b * sqrt(3 - b**2) / 2 - 3 * asin(sqrt(3) * b / 3) / 2 + 3 * pi / 4
    assert verify_numerically(value, sqrt(3 - y**2), y, b, sqrt(3), [eq(b**2 - 3, 0)]) is True
    found = definite_integral(2 * sqrt(3 - y**2), (y, b, sqrt(3)), [eq(b**2 - 3, 0)], special_values=False)
    assert not is_unevaluated(found)


def test_integral_node_values() -> None:
    # the value of a definite Integral node went to SymPy's evalf through
    # the bridge; now mpmath's tanh-sinh quadrature of the native
    # integrand, confirmed at a higher precision
    from sympy_extras.functions import besselj, floor
    with mpmath.workprec(80):
        series = mpmath.nsum(lambda n: (-1)**(n + 1) / n**n, [1, mpmath.inf])
        cases = [(Integral(exp(-x**2), x, Integer(0), oo), mpmath.sqrt(mpmath.pi) / 2),
                 (Integral(log(x), x, Integer(0), Integer(1)), mpmath.mpf(-1)),
                 (Integral(x**x, x, Integer(0), Integer(1)), series),
                 (Integral(besselj(0, x), x, Integer(0), Integer(3)), mpmath.quad(lambda t: mpmath.besselj(0, t), [0, 3])),
                 (Integral(x**Rational(-3, 2), x, Integer(161), oo), 2 / mpmath.sqrt(161)),
                 # a single tanh-sinh rule over (-326, 500) misses the peak and estimates no error
                 (Integral(exp(-x**2), x, Integer(-326), Integer(500)), mpmath.sqrt(mpmath.pi)),
                 # kinks and jumps are nodes of the subdivision (SymPy's evalf gives 5 digits)
                 (Integral(abs_(x - Rational(1, 3)), x, Integer(0), Integer(1)), mpmath.mpf(5) / 18),
                 (Integral(Piecewise((x, x < Rational(1, 2)), (1 - x, True)), x, Integer(0), Integer(1)),
                  mpmath.mpf(1) / 4),
                 (Integral(floor(2 * x), x, Integer(0), Integer(3)), mpmath.mpf(15) / 2)]
        for e, known in cases:
            assert e.is_number
            value = numeric_value(e, 80)
            assert value is not None and abs(value - known) < mpmath.mpf(10)**-20, e
    # not accurate: no value (SymPy's evalf prints garbage digits)
    assert numeric_value(Integral(sin(x) / x, x, Integer(0), oo), 53) is None
    assert Integral(exp(-x), x).is_number is False


def _branches_check(value: Expr, f: Expr, lower: Expr, upper: Expr, assumptions: list[Boolean],
                    inside: tuple[Expr, ...] = ()) -> list[Boolean]:
    """The conditions of the evaluated branches of a ``Piecewise`` value,
    each branch checked numerically on samples of its own region."""
    assert isinstance(value, Piecewise), value
    conditions: list[Boolean] = []
    earlier: list[Boolean] = []
    for branch, condition in _pairs(value):
        if not is_unevaluated(branch):
            region = and_(condition, *[not_(e) for e in earlier])
            assert verify_numerically(branch, f, x, lower, upper, assumptions + [region], samples=3,
                                      inside=inside) is True, \
                (branch, condition)
            conditions.append(condition)
        earlier.append(condition)
    return conditions


def test_cases_of_singularities_against_symbolic_endpoints() -> None:
    # issue #75: a singularity whose position against symbolic endpoints
    # the assumptions do not settle gives the cases of the parameters, each
    # checked on samples of its region, the divergent ones left to the
    # unevaluated branch
    p, q = Symbol('p'), Symbol('q')
    # the three finite cases of 1/(x**2 - 1) (both endpoints below -1,
    # between -1 and 1, above 1), where the limits at the symbolic
    # endpoints ran out of the budget of all but one
    value = definite_integral(1 / (x**2 - 1), (x, p, q), p < q)
    assert set(_branches_check(value, 1 / (x**2 - 1), p, q, [p < q])) \
        == {(p > 1) | (q < -1) | ((p > -1) & (q < 1))}
    assert isinstance(value, Piecewise) and is_unevaluated(_pairs(value)[-1][0])
    # the poles a < b against (0, 1): the rational integrator's logarithms
    # cancelled, both below, both above, or around the range
    f = 1 / ((x - p) * (x - q))
    value = definite_integral(f, (x, 0, 1), p < q)
    assert set(_branches_check(value, f, Integer(0), Integer(1), [p < q])) \
        == {(p > 1) | (q < 0) | ((q > 1) & (p < 0))}
    # a radical point: the case sqrt(c) > 1 written c > 1, so that it has
    # samples
    value = definite_integral(1 / (x**2 - c), (x, 0, 1), c > 0)
    assert _branches_check(value, 1 / (x**2 - c), Integer(0), Integer(1), [c > 0]) == [c > 1]
    # a kink at an endpoint: the closed cases of Abs(x) by a weak sign
    value = definite_integral(abs_(x), (x, p, q))
    assert len(_branches_check(value, abs_(x), p, q, [], (Integer(0),))) == 4


def test_rational_trigonometric_integrands_over_whole_periods() -> None:
    # 1/(c + cos(x)) over (0, 2*pi) under c > 1 came back unevaluated: the
    # range was cut into quarter periods first, which spent the time limit,
    # and the residues inside the unit circle came after them
    value = definite_integral(1 / (c + cos(x)), (x, 0, 2 * pi), c > 1)
    assert not is_unevaluated(value)
    expected = mpmath.quad(lambda t: 1 / (3 + mpmath.cos(t)), [0, mpmath.pi, 2 * mpmath.pi])
    assert abs(_number(value.subs(c, 3)) - complex(expected)) < 1e-12
    f = (1 - k**2) / (1 - 2 * k * cos(x) + k**2)
    assert definite_integral(f, (x, 0, 2 * pi), [k > 0, k < 1]) == 2 * pi


def test_integer_parts_over_numeric_ranges() -> None:
    # floor, ceiling and frac came back unevaluated: the range is cut where
    # their argument crosses an integer (each value against a sum by hand,
    # or mpmath with the cuts)
    third = Rational(1, 3)
    assert definite_integral(floor(x), (x, 0, Rational(7, 2))) == Rational(9, 2)
    assert definite_integral(x * ceiling(x), (x, -1, 2)) == Rational(7, 2)
    assert definite_integral(frac(x), (x, 0, 3)) == Rational(3, 2)
    value = definite_integral(floor(x**2), (x, 0, 2))
    assert abs(_number(value) - _number(5 - sqrt(2) - sqrt(3))) < 1e-20
    # not monotone: the critical point of 3*sin(x) at pi/2 bounds the levels
    value = definite_integral(floor(3 * sin(x)), (x, 0, pi))
    assert abs(_number(value) - _number(2 * pi - 2 * asin(third) - 2 * asin(2 * third))) < 1e-20
    value = definite_integral(frac(x)**2 * exp(x), (x, 0, 2))
    expected = mpmath.quad(lambda t: (t - mpmath.floor(t))**2 * mpmath.exp(t), [0, 1, 2])
    assert abs(_number(value) - complex(expected)) < 1e-12
    # a symbolic endpoint is not cut: only the polynomials in the integer
    # parts have a closed form there (test_definite_issue_53.py)
    assert is_unevaluated(definite_integral(exp(floor(x)), (x, 0, a)))


def test_square_root_of_a_quadratic_between_ends_with_parameters() -> None:
    # the bug: logarithms of complex numbers with sqrt(x - 1) after 8 s, which the next integration of a
    # volume did not integrate (two minutes for a quarter of the unit ball)
    x, y = Symbol('x'), Symbol('y')
    edge, inside = sqrt(1 - x**2), and_(x > 0, x < 1)
    quarter = definite_integral(2*sqrt(1 - x**2 - y**2), (y, 0, edge), inside)
    assert quarter == pi*(1 - x**2)/2
    assert definite_integral(quarter, (x, 0, 1)) == pi/3
    # the angle of an end sqrt(1 - x**2) is asin(x) itself, and not asin(sqrt(1 - x**2))
    left = and_(x < 0, x > -sqrt(2)/2)
    chord = definite_integral(2*sqrt(1 - y)*sqrt(1 + y), (y, -edge, x), left)
    assert chord == 2*asin(x) + pi/2
    assert definite_integral(chord, (x, -sqrt(2)/2, 0)) == 2 - sqrt(2)


def test_one_form_of_a_square_root_for_all_the_parameters() -> None:
    # the form read at a sample is taken only when the assumptions prove the signs it depends on
    x, y, a = Symbol('x'), Symbol('y'), Symbol('a')
    edge = sqrt(1 - x**2)
    inside = _Integrator(and_(x > 0, x < 1))
    assert inside._has_one_radical_form(sqrt(1 - x**2 - y**2), y, Integer(0), edge)
    # a radicand negative at an end, a convex one, an end in no order, a denominator
    assert not inside._has_one_radical_form(sqrt(Rational(1, 2) - x**2 - y**2), y, Integer(0), edge)
    assert not inside._has_one_radical_form(sqrt(y**2 - x**2), y, x, Integer(1))
    assert not inside._has_one_radical_form(sqrt(1 - y**2), y, a, edge)
    assert not inside._has_one_radical_form(sqrt(1 - y**2)/(y + 2), y, Integer(0), edge)


def test_exponential_growth_at_a_singularity() -> None:
    # exp(c/h) with c > 0 is not integrable at h = 0 and the integrand is positive: the integral is oo, at once
    x, a = Symbol('x'), Symbol('a')
    edge = sqrt(1 - a**2)
    start = clock()
    assert definite_integral(exp(-1/x), (x, -1, 1)) == oo
    assert definite_integral(exp(1/x**2), (x, 0, oo)) == oo
    assert definite_integral(-x*exp(1/x), (x, 0, 1)) == -oo
    assert definite_integral(exp(-1/(x*(x - 1))), (x, 0, 1)) == oo
    # the pole of the exponent at 2 is removable, the one at -2 is not
    assert definite_integral(exp((x - 2)/(x**2 - 4)), (x, -2, 3)) == oo
    assert definite_integral(exp(a/x), (x, 0, 1), a > 0) == oo
    # the exponent vanishes at a = 0, where the integral is the length of the range
    found = definite_integral(exp(-a**2/x), (x, -1, 1), and_(a > -1, a < 1))
    assert found.subs(a, 0) == 2 and found.subs(a, Rational(1, 2)) == oo and found.subs(a, Rational(-1, 3)) == oo
    # (the bug: 23 s in the antiderivative and its limits, and no value)
    found = definite_integral(exp(-a**2/x), (x, -edge, edge), and_(a > -1, a < 1))
    assert found.subs(a, Rational(1, 2)) == oo
    assert clock() - start < 15*settings.time_scale
    # from the other side it is integrable, and an oscillating integrand has no sign
    reference = float(mpmath.quad(lambda t: mpmath.exp(-1/t), [0, 1]))
    assert abs(_number(definite_integral(exp(-1/x), (x, 0, 1))) - reference) < 1e-12
    integrator = _Integrator(None)
    assert integrator._exponential_divergence(exp(1/x**2 + I/x), x, Integer(0), Integer(1)) is None
    assert integrator._exponential_divergence((x - Rational(1, 2))*exp(1/x), x, Integer(0), Integer(1)) is None
    assert integrator._exponential_divergence(exp(a/x), x, Integer(0), Integer(1)) is None
    assert not integrator.diverges_exponentially(exp(-1/x), x, Integer(0), Integer(1))


def test_binomial_differentials_in_a_sum() -> None:
    # the bug: the range mapped to (0, 1) hid the binomials, and the integrals spent the time limit unevaluated
    x = Symbol('x')
    end = -sqrt(129)/12 - Rational(3, 4)
    cases = [(x + 3 - sqrt(x**4 + 2*x)/x, Integer(-3), end, lambda t: t + 3 - mpmath.sqrt(t**4 + 2*t)/t),
             (x + sqrt(x**3 - 2), Integer(0), Integer(2), lambda t: t + mpmath.sqrt(mpmath.mpc(t**3 - 2))),
             (x*(1 + sqrt(x**7 + 1)), Integer(0), Integer(1), lambda t: t*(1 + mpmath.sqrt(t**7 + 1))),
             (1/(x + 3) + sqrt(x**5 + 1), Integer(-1), Integer(3), lambda t: 1/(t + 3) + mpmath.sqrt(t**5 + 1))]
    for f, a, b, g in cases:
        found = definite_integral(f, (x, a, b))
        assert not is_unevaluated(found)
        ends = [mpmath.mpf(_number(a).real), mpmath.mpf(_number(b).real)]
        cuts = [mpmath.cbrt(2)] if ends[0] < mpmath.cbrt(2) < ends[1] else []
        assert abs(_number(found) - complex(mpmath.quad(g, [ends[0], *cuts, ends[1]]))) < 1e-9
    # nothing is claimed across a pole of the rational part
    assert is_unevaluated(definite_integral(sqrt(x**4 + 2) + 1/(x + 1), (x, -3, 0)))


def test_mellin_values_on_the_whole_strip_with_their_isolated_values() -> None:
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    s = Symbol('s')

    def at(value: Expr, point: Expr) -> complex:
        return _number(piecewise_fold(value.xreplace({s: point})))

    # gamma(s) - gamma(s)/2**s held for s > 0 alone, where each exponential converges, and had no case at
    # s = 0, where it is nan: the integral converges for s > -1 and is log(2) at s = 0
    value = definite_integral(x**(s - 1)*(exp(-x) - exp(-2*x)), (x, 0, oo))
    assert abs(at(value, Integer(0)) - math.log(2)) < 1e-12
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda t: t**mpmath.mpf(-1.5)*(mpmath.exp(-t) - mpmath.exp(-2*t)), [0, 1, mpmath.inf])
    assert abs(at(value, Rational(-1, 2)) - complex(expected)) < 1e-12
    # the same over (0, 1): lowergamma(s, 1) - lowergamma(s, 2)/2**s for s > -1, its case at s = 0
    value = definite_integral(x**(s - 1)*(exp(-x) - exp(-2*x)), (x, 0, 1))
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda t: t**mpmath.mpf(-1.5)*(mpmath.exp(-t) - mpmath.exp(-2*t)), [0, 1])
        at_zero = mpmath.quad(lambda t: (mpmath.exp(-t) - mpmath.exp(-2*t))/t, [0, 1])
    assert abs(at(value, Rational(-1, 2)) - complex(expected)) < 1e-12
    assert abs(at(value, Integer(0)) - complex(at_zero)) < 1e-12
    # cos(x) - cos(2*x): the strip (-2, 1), with the case log(2) at s = 0 (gamma(s/2)*(2**s - 1))
    value = definite_integral(x**(s - 1)*(cos(x) - cos(2*x)), (x, 0, oo))
    assert abs(at(value, Integer(0)) - math.log(2)) < 1e-12
    assert abs(at(value, Integer(-1)) - math.pi/2) < 1e-12


def test_power_times_sine_is_not_refuted_by_a_diverging_quadrature() -> None:
    # the tanh-sinh rule gave -9.3e20 with an error estimate of 1 for x**(-1/8)*sin(x) over (0, oo), an
    # error small against that number: the correct value 2**a*sqrt(pi)*gamma((a + 1)/2)/(2*gamma(1 -
    # a/2)) of the Mellin method was refuted at a = 7/8 and the integral left unevaluated
    found = _quadrature(x**Rational(-1, 8)*sin(x), x, Integer(0), oo)
    assert found is not None and abs(found - complex(mpmath.gamma(0.875)*mpmath.sin(mpmath.pi*0.4375))) < 1e-9
    # (but a part which does not oscillate is beyond the extrapolation of quadosc: 1.767082, not
    # 9*pi/16 = 1.767146, refuted the value of (1 - cos(a*x))/x**2, GR 3.782.2)
    found = _quadrature((1 - cos(Rational(9, 8)*x))/x**2, x, Integer(0), oo)
    assert found is None or abs(found - 9*math.pi/16) < 1e-9
    s = Symbol('s')
    value = definite_integral(x**(s - 1)*sin(x), (x, 0, oo), [s > -1, s < 1])
    assert not is_unevaluated(value)
    assert abs(_number(value.xreplace({s: Rational(1, 2)})) - math.sqrt(math.pi/2)) < 1e-12


def test_a_non_decaying_oscillation_has_no_value() -> None:
    # quadosc summed cos(x) - cos(2*x) over (0, oo) to 0, which confirmed the 0 of the regularised Mellin
    # method: the integral does not converge
    assert _quadrature(cos(x) - cos(2*x), x, Integer(0), oo) is None
    assert definite_integral(cos(x) - cos(2*x), (x, 0, oo)) != 0


def test_mellin_values_of_sums_whose_terms_converge_nowhere_together() -> None:
    from sympy_extras.functions import besselj
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    s = Symbol('s')

    def at(value: Expr, point: Expr) -> complex:
        return _number(piecewise_fold(value.xreplace({s: point})))

    # log(1 + x) converges for -1 < s < 0 and -x nowhere: the integral of the sum, which converges for
    # -2 < s < -1, was left unevaluated; it is the continuation pi/(s*sin(pi*s)) of the first term
    value = definite_integral(x**(s - 1)*(log(1 + x) - x), (x, 0, oo))
    with mpmath.workdps(80):
        for point in (Rational(-3, 2), Rational(-7, 4)):
            p = mpmath.mpf(point.p)/point.q
            # (the tail of -t**p integrated by hand)
            expected = (mpmath.quad(lambda t: t**(p - 1)*(mpmath.log1p(t) - t), [0, 1])
                        + mpmath.quad(lambda t: t**(p - 1)*mpmath.log1p(t), [1, mpmath.inf]) + 1/(p + 1))
            assert abs(at(value, point) - complex(expected)) < 1e-12
    # (and nothing outside the strip)
    assert is_unevaluated(piecewise_fold(value.xreplace({s: Rational(-1, 2)})))
    # exp(-x) - 1 + x: gamma(s) for -2 < s < -1
    value = definite_integral(x**(s - 1)*(exp(-x) - 1 + x), (x, 0, oo))
    with mpmath.workdps(80):
        p = mpmath.mpf(-1.5)
        expected = (mpmath.quad(lambda t: t**(p - 1)*(mpmath.expm1(-t) + t), [0, 1])
                    + mpmath.quad(lambda t: t**(p - 1)*mpmath.exp(-t), [1, mpmath.inf]) + 1/p - 1/(p + 1))
    assert abs(at(value, Rational(-3, 2)) - complex(expected)) < 1e-12
    # besselj(0, x) - 1 for -2 < s < 0: the order of decay of besselj was not found
    value = definite_integral(x**(s - 1)*(besselj(0, x) - 1), (x, 0, oo))
    with mpmath.workdps(30):
        p = mpmath.mpf(-1)/3
        expected = (mpmath.quad(lambda t: t**(p - 1)*(mpmath.besselj(0, t) - 1), [0, 1])
                    + mpmath.quadosc(lambda t: t**(p - 1)*mpmath.besselj(0, t), [1, mpmath.inf], omega=1) + 1/p)
    assert abs(at(value, Rational(-1, 3)) - complex(expected)) < 1e-12
    # a product with a sum: x**(s - 1)*(x/(1 + x)**2 - exp(-x)) was left unevaluated (expanded, (1 + x)**2
    # is no kernel of the table); it is pi*s/sin(pi*s) - gamma(s) for 0 < s < 1
    value = definite_integral(x**(s - 1)*(x/(1 + x)**2 - exp(-x)), (x, 0, oo))
    with mpmath.workdps(30):
        expected = mpmath.quad(lambda t: t**mpmath.mpf(-0.5)*(t/(1 + t)**2 - mpmath.exp(-t)), [0, 1, mpmath.inf])
    assert abs(at(value, Rational(1, 2)) - complex(expected)) < 1e-12


def test_cases_at_real_roots_of_an_irreducible_cubic() -> None:
    from sympy_extras._special_values import equality_points
    from sympy_extras.integrals.indefinite import indefinite_integral
    from sympy_extras.polys.complexrootof import ComplexRootOf
    from sympy_extras.functions.elementary.trigonometric import Cos
    s = Symbol('s')
    # the roots of s**3 - 3*s + 1 are complex radicals (casus irreducibilis), and the integral of
    # exp((s**3 - 3*s + 1)*x) over (0, 1), (exp(c) - 1)/c, had no case where c is 0: they are
    # 2*cos(2*pi/9), 2*cos(4*pi/9) and -2*cos(pi/9), where the integral is 1
    value = definite_integral(exp((s**3 - 3*s + 1)*x), (x, 0, 1))
    points = equality_points(value, [s])
    assert len(points) == 3
    for point in points:
        root = point[s]
        assert root.has(Cos)
        assert abs(_number(root**3 - 3*root + 1)) < 1e-20
    assert isinstance(value, Piecewise) and value.args[0].expr == 1
    # the antiderivative too
    assert len(equality_points(indefinite_integral(exp((s**3 - 3*s + 1)*x), x), [s])) == 3
    # no trigonometric form (the angle acos(-3*sqrt(3)/16) is no rational multiple of pi): CRootOf
    value = definite_integral(exp((s**3 - 4*s + 1)*x), (x, 0, 1))
    points = equality_points(value, [s])
    assert len(points) == 3 and all(isinstance(point[s], ComplexRootOf) for point in points), value
    assert isinstance(value, Piecewise) and value.args[0].expr == 1


def test_cases_at_roots_of_a_cubic_for_a_real_parameter_are_not_repeated() -> None:
    # for a real parameter the integrator's generic branch holds under inequalities with the CRootOf of
    # the roots, followed by unevaluated integrals at each CRootOf; after the cases at the same roots in
    # cosine form these were unreachable (the bug: four disjunctions of inequalities, three
    # Integral(..., Eq(a, CRootOf(...))) branches and a final Integral(..., True))
    from sympy_extras.core.logic import or_
    from sympy_extras.functions.elementary.piecewise import piecewise
    from sympy_extras.polys.complexrootof import rootof
    a = Symbol('a', real=True)
    c = a**3 - 3*a + 1
    value = definite_integral(exp(c*x), (x, 0, 1))
    roots = or_(eq(a, -2*cos(pi/9)), eq(a, 2*cos(2*pi/9)), eq(a, 2*cos(4*pi/9)))
    assert value == piecewise((Integer(1), roots), ((exp(c) - 1)/c, True)), value
    # CRootOf only (no cosine form): the generic condition is True too
    c = a**3 - 4*a + 1
    value = definite_integral(exp(c*x), (x, 0, 1))
    roots = or_(*[eq(a, rootof(c, i)) for i in range(3)])
    assert value == piecewise((Integer(1), roots), ((exp(c) - 1)/c, True)), value
