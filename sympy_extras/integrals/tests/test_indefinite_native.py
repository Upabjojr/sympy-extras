"""Tests of the native verified indefinite integration driver, on core
objects (:mod:`sympy_extras.integrals.indefinite`)."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.assumptions.ask import Assumptions
from sympy_extras.core import I, Integer, Rational, S
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.symbol import Symbol
from sympy_extras.functions import asin, atan, cos, exp, log, sign, sin, sqrt, tan
from sympy_extras.functions.elementary.exponential import Log
from sympy_extras.functions.elementary.piecewise import Piecewise
from sympy_extras.integrals import indefinite
from sympy_extras.integrals.definite import _numeric_function
from sympy_extras.integrals.indefinite import (conjugate_logarithms, indefinite_integral, is_antiderivative, real_form,
                                               verified_antiderivative)
from sympy_extras.integrals.integral import Integral, is_unevaluated

x, k, a = Symbol('x'), Symbol('k'), Symbol('a')


def test_the_typed_methods_answer_on_core_objects() -> None:
    expected = {
        sqrt(1 - x**2): 'radicals', x / (x**2 + 1): 'rational', x * exp(x): 'exponential',
        tan(x)**3: 'trigonometric', 1 / (x * (log(x)**2 + 1)): 'risch', 1 / (x**3 + 1): 'rational',
        x / sqrt(x**4 + 1): 'trager', exp(x) * sin(x): 'trigonometric', log(x)**2: 'risch',
        sqrt(1 + x**3): 'binomial'}
    for f, method in expected.items():
        found = verified_antiderivative(f, x)
        assert found is not None and found[1] == method, (f, found)
        assert is_antiderivative(found[0], f, x) is True
    assert indefinite_integral(sqrt(1 - x**2), x) == x * sqrt(1 - x**2) / 2 + asin(x) / 2


def test_the_meijer_route_comes_last_and_is_checked() -> None:
    # the native Meijer G-function route (SymPy's meijerint and integrate
    # were the last methods, through the face) answers on core objects
    found = verified_antiderivative(sin(x), x, methods=['meijer'])
    assert found == (-cos(x), 'meijer')
    names = [name for name, _ in indefinite.METHODS]
    assert names[-2:] == ['manual', 'meijer']
    # SymPy's integrate is no longer a method
    assert 'sympy' not in names


def test_manual_method_is_native() -> None:
    # SymPy's manualintegrate was reached through indefinite_sympy; the
    # port answers without SymPy, with SymPy's form
    t = Symbol('t')
    found = verified_antiderivative(t**2*cos(3*t - 1), t, methods=['manual'])
    assert found == (t**2*sin(3*t - 1)/3 + 2*t*cos(3*t - 1)/9 - 2*sin(3*t - 1)/27, 'manual')


def test_the_unevaluated_integral_is_a_core_node() -> None:
    F = indefinite_integral(x**x, x)
    assert isinstance(F, Integral) and F.function == x**x and F.variable == x
    assert is_unevaluated(F) and not is_unevaluated(x**2)
    assert F.diff(x) == x**x and str(F) == 'Integral(x**x, x)'
    # the derivative in a parameter goes under the integral sign
    G = Integral(exp(a * x**2), x)
    assert G.diff(a) == Integral(x**2 * exp(a * x**2), x) and G.diff(k) == S.Zero
    assert G.subs(a, 2) == Integral(exp(2 * x**2), x)
    # the variable of an indefinite integral is free: substituting it is a change of variable (it was
    # ignored; open bugs, group A, sympy/sympy#11394, #11388), as in SymPy
    assert G.subs(x, k) == Integral(exp(a * k**2), k)


def test_the_unevaluated_integral_converts_to_sympys() -> None:
    import sympy
    from sympy_extras.interop import to_sympy
    converted = to_sympy(Integral(x**x, x))
    sx = sympy.Symbol('x')
    assert converted == sympy.Integral(sx**sx, sx)


def test_wrong_candidates_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(f: Expr, v: Symbol, assumptions: Assumptions) -> Expr:
        return cos(v)

    monkeypatch.setattr(indefinite, 'METHODS', [('wrong', wrong)])
    assert indefinite_integral(sin(x), x) == Integral(sin(x), x)
    assert verified_antiderivative(sin(x), x) is None


def test_is_antiderivative() -> None:
    assert is_antiderivative(log(x**2 + 1) / 2, x / (x**2 + 1), x) is True
    assert is_antiderivative(sin(x), sin(x), x) is False
    assert is_antiderivative(Integral(exp(-x**2), x), exp(-x**2), x) is None
    # the numerical fallback: an identity cancel does not see
    assert is_antiderivative(x * sqrt(1 - x**2) / 2 + asin(x) / 2, sqrt(1 - x**2), x) is True
    # the jump of sign(x) is not a test point
    assert is_antiderivative(x**2 * sign(x) / 2, x * sign(x), x) is True
    # right for x > 0 only: the points of both signs see it
    from sympy_extras.functions import asinh
    assert is_antiderivative(-asinh(1 / x), 1 / (x * sqrt(x**2 + 1)), x) is False
    assert is_antiderivative(-asinh(1 / x), 1 / (x * sqrt(x**2 + 1)), x, [x > 0]) is not False


def test_real_forms() -> None:
    F = -I * log(x - I) / 2 + I * log(x + I) / 2
    assert conjugate_logarithms(F, x) == atan(x)
    assert real_form(F, 1 / (x**2 + 1), x) == atan(x)
    # the antiderivative of -1/(x**2 + 1): no real rewriting checks against 1/(x**2 + 1)
    assert real_form(-F, 1 / (x**2 + 1), x).has(I)
    assert not indefinite_integral(1 / (x**4 + 1), x).has(I)
    # the dummy of the real variable has a name of its own (the typed
    # polynomials identify symbols by name)
    assert conjugate_logarithms(-I * log(x - I) / 2 + I * log(x + I) / 2 + log(x), x) == atan(x) + log(x)
    # an imaginary multiple of the logarithm of a real argument, not one of
    # a pair, is kept (it was dropped)
    assert conjugate_logarithms(F + I * log(x), x) == atan(x) + I * log(x)


def test_special_values_in_sympys_form() -> None:
    F = indefinite_integral(exp(k * x), x)
    assert isinstance(F, Piecewise) and str(F) == 'Piecewise((exp(k*x)/k, Ne(k, 0)), (x, True))'
    assert indefinite_integral(exp(k * x), x, special_values=False) == exp(k * x) / k


def test_the_assumptions_reach_the_typed_methods() -> None:
    b, c = Symbol('b'), Symbol('c')
    Q = a + b * x + c * x**2
    facts = [a > 0, b > 0, c > 0, 4 * a * c - b**2 > 0]
    found = verified_antiderivative(sqrt(Q) / x, x, facts)
    assert found is not None and found[1] == 'radicals'
    assert is_antiderivative(found[0], sqrt(Q) / x, x, facts) is True


def test_substitutions_and_rewritings() -> None:
    f = 1 / (x**Rational(1, 3) + sqrt(x))
    found = verified_antiderivative(f, x, methods=['rewriting'])
    assert found is not None and found[1] == 'rewriting' and is_antiderivative(found[0], f, x) is True


def test_every_sample_of_the_parameters_is_tested() -> None:
    # SymPy's Meijer G antiderivative of log(Abs(c - x)) is right for x < c
    # only (F' - f = I*pi beyond c): the first sample of c was large, every
    # test point lay below it, and the candidate was accepted
    from sympy_extras.functions import abs_
    c = Symbol('c')
    F = -c * log(1 - x / c) + x * log(1 - x / c) + x * log(abs_(c)) - x
    assert is_antiderivative(F, log(abs_(c - x)), x) is not True
    # a right candidate with a parameter still checks on every sample
    assert is_antiderivative(exp(c * x) / c, exp(c * x), x) is True
    assert is_antiderivative(x * log(c * x) - x, log(c * x), x) is True



def test_a_jump_of_the_integrand_is_not_kept_in_the_antiderivative() -> None:
    from sympy_extras.integrals.indefinite import verified_antiderivative
    y_ = Symbol('y')
    # SymPy's heurisch (the removed method 'sympy heurisch') took the
    # Piecewise for a constant, its derivative being zero almost
    # everywhere: y*Piecewise((1, y > 1), (0, True)) was returned, which
    # jumps at y = 1
    found = verified_antiderivative(Piecewise((1, y_ > 1), (0, True)), y_)
    assert found is not None
    F = found[0]
    near = [F.subs(y_, 1 + Rational(k, 10**6)) for k in (-1, 0, 1)]
    assert all(isinstance(v, Rational) and abs(v) <= Rational(1, 10**6) for v in near), near


def test_rational_functions_with_radical_coefficients() -> None:
    # the bug: the denominators were not factored over the field of their coefficients, and the roots of the
    # cubic were written by Cardano's formulas with I: 41 s for the first one, whose derivative took minutes
    root = Integer(11)**Rational(1, 3)
    for f in (1/(x**3 - 12*root*x/11 + 1), 1/((x**2 - 2)*(x - sqrt(2))*(x + 3))):
        F = indefinite_integral(f, x)
        assert not is_unevaluated(F) and not F.has(I), f
        # against the quadrature of the integrand on a range without poles
        g = _numeric_function(f, x)
        difference = numeric_value(F.subs(x, 5) - F.subs(x, 4), 80)
        assert difference is not None and abs(difference - mpmath.quad(g, [4, 5])) < 1e-12, f


def _checked_derivative(F: Expr, f: Expr) -> None:
    """The difference quotient of ``F`` against ``f`` with 40 digits."""
    for point in (Rational(-33, 10), Rational(-31, 100), Rational(77, 100), Rational(29, 10)):
        h = Rational(1, 10**12)
        with mpmath.workdps(45):
            values = [numeric_value(e, 150) for e in (F.subs(x, point + h), F.subs(x, point - h), f.subs(x, point))]
            above, below, expected = [mpmath.mpmathify(v) for v in values if v is not None]
            assert abs((above - below)*10**12/2 - expected) < mpmath.mpf(10)**-18*(1 + abs(expected)), (f, point)


def test_rational_functions_with_radicals_in_the_coefficients() -> None:
    from sympy_extras._timeout import clock
    from sympy_extras.polys.rootoftools import RootSum
    # the bug: 64 s, the denominator was not factored over QQ(sqrt(2), sqrt(3)), sqrt(6) in its expanded
    # coefficients not being one of the constants of the integrand: Cardano's formulas
    f = 1/((x**2 - 2)*(x - sqrt(2))*(x + sqrt(3)))
    start = clock()
    F = indefinite_integral(f, x)
    assert clock() - start < 20
    assert not is_unevaluated(F) and not F.has(I, RootSum) and len(F.atoms(Log)) == 3
    _checked_derivative(F, f)
    # 43 s: Cardano's formulas for the roots of an irreducible cubic; the sum over the poles
    f = 1/(x**3 + sqrt(2)*x + 1)
    start = clock()
    F = indefinite_integral(f, x)
    assert clock() - start < 10
    assert isinstance(F, RootSum)
    _checked_derivative(F, f)
    # a power of it, another factor beside it, a polynomial part, a quartic, degree 5 (not found before)
    for f in (1/(x**3 + sqrt(2)*x + 1)**2, 1/((x - sqrt(2))*(x**3 + sqrt(3)*x + 1)), x**5/(x**3 + sqrt(2)*x + 1),
              x/(x**4 + sqrt(2)*x + 1), (x**2 + 1)/(x**5 + sqrt(2)*x + 1)):
        F = indefinite_integral(f, x)
        assert F.has(RootSum), f
        _checked_derivative(F, f)
    # the polynomials in (x - s)**k keep their radicals; the terms of the numerator are taken one by one
    # ((x + 1)/(x**4 + sqrt(2)*x**2 + 1) was left unevaluated after 110 s)
    for f in (1/(x**3 + sqrt(2)), 1/((x - 1)**3 + sqrt(2)), (x + 1)/(x**4 + sqrt(2)*x**2 + 1)):
        F = indefinite_integral(f, x)
        assert not is_unevaluated(F) and not F.has(RootSum), f
        _checked_derivative(F, f)


def test_rational_functions_whose_roots_need_the_formulas() -> None:
    from sympy_extras._timeout import clock
    from sympy_extras.polys.rootoftools import RootSum
    # the bugs: 1/(x**4 + x + 1) took 43 s, Ferrari's formulas in nested complex radicals which no rewriting
    # made real, and 1/(x**3 - 3*x + 1) 30 s, Cardano's in the casus irreducibilis: the sums over the poles,
    # as SymPy has them; with a cubic of one real root, a quartic and a factor which needs no formula
    for f in (1/(x**4 + x + 1), 1/(x**3 - 3*x + 1), x**6/((x**3 - 3*x + 1)*(x**4 + x + 1)),
              (x**2 + 1)/((x**3 - 3*x + 1)**2*(x - 1)*(x**2 + 1))):
        start = clock()
        F = indefinite_integral(f, x)
        assert clock() - start < 15, f
        assert F.has(RootSum) and not F.has(I), f
        _checked_derivative(F, f)
    # Cardano's formulas in real radicals stay (1/(x**3 + x + 1) is SymPy's form), the biquadratic and binomial
    # quartics keep their radicals; the checks of the cube roots, 20 s for 1/(x**5 + x + 1) and 17 s for the
    # (-1)**(1/3) of (x**2 + x + 1)/(x**3 + sqrt(2)), go to the numbers at once
    for f in (1/(x**3 + x + 1), 1/(x**5 + x + 1), (x**2 + x + 1)/(x**3 + sqrt(2)), 1/(x**4 + 4)):
        start = clock()
        F = indefinite_integral(f, x)
        assert clock() - start < 12, f
        assert not is_unevaluated(F) and not F.has(RootSum), f
        _checked_derivative(F, f)


def test_the_vanishing_leading_coefficient_of_a_root_sum_gets_a_case() -> None:
    # the bug: 1/(x**3 + a) gave RootSum(27*_t**3*a**2 - 1, Lambda(_t, _t*log(3*_t*a + x))) alone, which at a = 0
    # is the sum over the roots of -1, 0, not an antiderivative of 1/x**3; 1/(a*x**3 + x + 1) had no case at
    # a = -4/27, where the cubic has a double root
    for f, value in ((1/(x**3 + a), Integer(0)), (1/(x**4 + a), Integer(0)), (x/(x**3 + a), Integer(0)),
                     (1/(a*x**3 + x + 1), Rational(-4, 27))):
        F = indefinite_integral(f, x)
        assert isinstance(F, Piecewise), f
        _checked_derivative(F.subs(a, value), f.subs(a, value))


def test_every_branch_of_a_piecewise_candidate_is_tested() -> None:
    from sympy_extras.functions import abs_
    # the bug: the Meijer G antiderivative of sqrt(Abs(x + 1)), Piecewise((2*(x + 1)**(3/2)/3 in gamma
    # functions, Abs(x) < 1), (-sqrt(2)*sqrt(pi)*x*meijerg(((0, 3/2), (3/4,)), ((0,), (-1, 3/4)),
    # x*exp_polar(-I*pi))/2, True)), was accepted: the second branch, I times an antiderivative for x > 1,
    # has no numerical value, and the points of the first branch alone were tested
    for f in (sqrt(abs_(x + 1)), sqrt(abs_(3*x + 2))):
        found = verified_antiderivative(f, x)
        if found is None:
            continue
        for point in (Integer(2), Integer(-3)):
            value = numeric_value(found[0].diff(x).subs(x, point), 100)
            expected = numeric_value(f.subs(x, point), 100)
            assert value is not None and expected is not None and abs(value - expected) < 1e-20, (f, point)


def test_cubic_denominator_has_the_case_of_its_double_root() -> None:
    from sympy_extras.core.function import diff
    from sympy_extras.functions.elementary.piecewise import piecewise_fold
    # the RootSum of 1/(x**3 + a*x + 1) degenerates where the leading coefficient 4*a**3 + 27 of its
    # polynomial vanishes, the double root of the denominator: the real root -3*2**(1/3)/2, a cubic
    # radical, was not listed (square roots only), and the answer had no case there
    value = indefinite_integral(1/(x**3 + a*x + 1), x)
    point = Rational(-3, 2) * Integer(2)**Rational(1, 3)
    special = piecewise_fold(value.xreplace({a: point}))
    assert isinstance(value, Piecewise) and not special.has(Piecewise)
    for sample in (Rational(1, 3), Integer(3), Rational(-5, 2)):
        derivative = numeric_value(diff(special, x).xreplace({x: sample}), 100)
        expected = numeric_value((1/(x**3 + a*x + 1)).xreplace({a: point, x: sample}), 100)
        assert derivative is not None and expected is not None
        assert abs(derivative - expected) < mpmath.mpf(10)**-20


def _increment(F: Expr, left: Expr, right: Expr) -> mpmath.mpc:
    upper, lower = numeric_value(F.subs(x, right), 100), numeric_value(F.subs(x, left), 100)
    assert upper is not None and lower is not None, (F, left, right)
    return upper - lower


def test_a_base_vanishing_on_an_interval_at_a_parameter_value_gets_a_case() -> None:
    # the bug: the antiderivative of the derivative of 3*log(x + 1 + y) - y/(x + 1), y = sqrt(x**2 + a*x + 1),
    # had the denominator 2*x**2 + (a + 2)*x + a + 2*(x + 1)*y, whose norm (x + 1)**2*(a**2 - 4) vanishes
    # identically at a = -2 (for x < 1, where the antiderivative was 0/0) and a = 2 (for x < -1); no case
    y = sqrt(x**2 + a * x + 1)
    f = (3 * log(x + 1 + y) - y / (x + 1)).diff(x)
    F = indefinite_integral(f, x)
    assert isinstance(F, Piecewise)
    # at a = -2 the integrand is 2/(x + 1)**2 for -1 < x < 1, at a = 2 it is 3/(x + 1) for x > -1
    assert abs(_increment(F.subs(a, -2), Rational(1, 4), Rational(1, 2)) - mpmath.mpf(4) / 15) < 1e-25
    assert abs(_increment(F.subs(a, 2), Integer(0), Integer(1)) - 3 * mpmath.log(2)) < 1e-25
    # the bug: the Euler substitution antiderivative of 2/((x + 1)*sqrt(a*x**2 + 1)) had no case at a = 0, where
    # its logarithms are those of the constants 0 and -2
    f = 2 / ((x + 1) * sqrt(a * x**2 + 1))
    F = indefinite_integral(f, x)
    assert isinstance(F, Piecewise)
    assert abs(_increment(F.subs(a, 0), Integer(0), Integer(1)) - 2 * mpmath.log(2)) < 1e-25
