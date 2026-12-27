"""Tests of the definite integration driver."""
from __future__ import annotations

import random
from typing import Optional

from sympy import (symbols, expand, exp, sin, cos, log, sqrt, oo, pi, S, Rational, Abs, Heaviside, Piecewise, Integral, I, Eq,
                   sign, Max, Min, simplify, gamma, DiracDelta, erf, EulerGamma, atan, asin, besselj, Si, E, tan, arg, cosh,
                   sinh, Ne, lambdify, acoth)
from sympy.core.basic import Basic
from sympy.core.expr import Expr
from sympy.core.symbol import Symbol
from sympy.logic.boolalg import And, Boolean, Not, Or
from sympy.testing.pytest import raises

from sympy_extras._testing import untyped
from sympy_extras._typing_sympy import ExprLike, as_boolean, as_expr, free_symbols, sorted_symbols
from sympy_extras.assumptions.facts_sympy import element
from sympy_extras.assumptions.ask_sympy import Assumptions
from sympy_extras.integrals.definite_sympy import definite_integral, conditional_integral, verify_numerically
from sympy_extras.integrals.conditions_sympy import ConditionalValue
from sympy_extras.settings import configure
from sympy_extras._numeric_sympy import core_expr, sympy_expr
from sympy_extras.assumptions.ask_sympy import _core_symbol
from sympy_extras.integrals import definite as native_definite
from sympy_extras.core.expr import Expr as CoreExpr
from sympy.core.sympify import sympify

x, k, t = symbols('x k t')
a, b, s = symbols('a b s', positive=True)


def _same(u: ExprLike, v: ExprLike) -> bool:
    return simplify(as_expr(u) - as_expr(v)) == 0


def _core(e: ExprLike) -> CoreExpr:
    return core_expr(sympify(e))


def _quadrature(f: ExprLike, variable: Symbol, lower: ExprLike, upper: ExprLike) -> Optional[complex]:
    """The quadrature of the native module on SymPy objects."""
    return native_definite._quadrature(_core(f), _core_symbol(variable), _core(lower), _core(upper))


def test_trivial_ranges() -> None:
    assert definite_integral(exp(-x), (x, 2, 2)) == 0
    # swapped bounds change the sign
    assert definite_integral(exp(-x), (x, oo, 0)) == -1
    # a constant integrand
    assert definite_integral(a, (x, 1, 3)) == 2 * a
    assert definite_integral(3 * exp(-x), (x, 0, oo)) == 3


def test_conditions_are_reported_or_decided() -> None:
    value = definite_integral(x**k / (x + 3), (x, 0, oo))
    assert isinstance(value, Piecewise)
    first, condition = value.args[0].args
    assert first == -3**k * pi / sin(pi * k) and condition == ((k > -1) & (k < 0))
    assert value.args[1].args[0] == Integral(x**k / (x + 3), (x, 0, oo))
    assert definite_integral(x**k / (x + 3), (x, 0, oo), (k > -1) & (k < 0)) == -3**k * pi / sin(pi * k)
    assert definite_integral(x**k / (x + 3), (x, 0, oo), conds='none') == -3**k * pi / sin(pi * k)
    # refuted: the integral diverges, nothing is claimed
    value = definite_integral(x**k / (x + 3), (x, 0, oo), k > 1)
    assert isinstance(value, Integral)
    found = conditional_integral(x**k / (x + 3), x, S.Zero, oo)
    assert isinstance(found, ConditionalValue) and found.condition == ((k > -1) & (k < 0))
    raises(ValueError, lambda: definite_integral(exp(-x), (x, 0, oo), conds='maybe'))


def test_the_bug_sympy_drops_the_upper_condition() -> None:
    # SymPy's integrate gives Piecewise((-3**k*pi/sin(pi*k), k > -1), ...):
    # the antiderivative is evaluated at 0 with its condition and the
    # divergence at oo for k >= 0 is missed
    found = conditional_integral(x**k / (x + 3), x, S.Zero, oo)
    assert found is not None and found.condition.subs(k, S.Half) is S.false


def test_splitting_at_the_kinks() -> None:
    # Integral(|x - 1|/sqrt(x), (x, 0, 2)) = 4/3 + (4/3 - 2 sqrt(2)/3)
    assert _same(definite_integral(Abs(x - 1) / sqrt(x), (x, 0, 2)), Rational(8, 3) - 2 * sqrt(2) / 3)
    # -1/2 over (0, 1) and 4 over (1, 3)
    assert definite_integral(sign(x - 1) * x, (x, 0, 3)) == Rational(7, 2)
    assert definite_integral(Heaviside(x - 1) * exp(-x), (x, 0, oo)) == exp(-1)
    assert definite_integral(Max(x, 1), (x, 0, 2)) == Rational(5, 2)
    assert definite_integral(Min(x, 1), (x, 0, 2)) == Rational(3, 2)
    assert definite_integral(Piecewise((x, x < 1), (1, True)), (x, 0, 2)) == Rational(3, 2)
    # sqrt(u**2) is |u|
    assert definite_integral(sqrt((x - 1)**2), (x, 0, 2)) == 1
    # the kinks of a periodic function inside a finite range
    assert _same(definite_integral(sqrt(1 - cos(x)), (x, 0, 2 * pi)), 4 * sqrt(2))


def test_singularities_inside_the_range() -> None:
    # the bug (SymPy): integrate(1/(x*sqrt((x + 1)**2)), (x, -oo, -2)) is
    # unevaluated and the antiderivative approach ignores |x + 1|
    assert definite_integral(1 / (x * sqrt((x + 1)**2)), (x, -oo, -2)) == -log(2)
    assert definite_integral(1 / (x * sqrt((x + 1)**2)), (x, 1, oo)) == log(2)
    # a non-integrable singularity inside: nothing is claimed (SymPy's
    # integrate returns log(2) + I*pi)
    with configure(numerical_checks=True):
        value = definite_integral(1 / x, (x, -1, 2))
    assert value.has(Integral)
    # an integrable one
    assert definite_integral(1 / sqrt(Abs(x)), (x, -1, 1)) == 4


def test_ranges_are_mapped() -> None:
    assert _same(definite_integral(x**2 * exp(-x), (x, 1, oo)), 5 * exp(-1))
    assert _same(definite_integral(exp(-x**2), (x, 1, 3)), sqrt(pi) * (erf(3) - erf(1)) / 2)
    assert _same(definite_integral(exp(-Abs(x)), (x, -oo, oo)), 2)
    assert definite_integral(exp(-x), (x, -oo, 0)) == oo
    assert _same(definite_integral(exp(x), (x, -oo, 0)), 1)
    # x = log(u) for a function of exp(x) on the real line
    assert _same(definite_integral(exp(x / 4) / (9 * exp(x / 2) + 4), (x, -oo, oo)), pi / 3)
    value = definite_integral(x * exp(x) * exp(k * x) / (exp(x) + 3), (x, -oo, oo), (k > -1) & (k < 0))
    assert verify_numerically(value, x * exp(x) * exp(k * x) / (exp(x) + 3), x, -oo, oo, (k > -1) & (k < 0))
    # x = 1/u between (1, oo) and (0, 1)
    assert _same(definite_integral(log(1 + 1 / x**2), (x, 1, oo)), pi / 2 - log(2))


def test_trigonometric_beta_integrals() -> None:
    assert _same(definite_integral(sqrt(sin(x)), (x, 0, pi / 2)), 2 * sqrt(pi) * gamma(Rational(3, 4)) / gamma(Rational(1, 4)))
    assert _same(definite_integral(sin(x)**Rational(1, 3) * cos(x)**Rational(1, 3), (x, 0, pi / 2)),
                 gamma(Rational(2, 3))**2 / (2 * gamma(Rational(4, 3))))
    assert _same(definite_integral(1 / sqrt(sin(x) * cos(x)), (x, 0, pi / 2)), gamma(Rational(1, 4))**2 / (2 * sqrt(pi)))
    # a range of several quarter periods
    assert _same(definite_integral(sin(x)**2, (x, 0, 2 * pi)), pi)
    assert _same(definite_integral(Abs(cos(x)), (x, 0, pi)), 2)
    # log(sin x) over (0, pi/2) is a Beta integral differentiated
    assert _same(definite_integral(log(sin(x)), (x, 0, pi / 2)), -pi * log(2) / 2)


def test_logarithms_and_powers() -> None:
    assert _same(definite_integral(x**a * log(x), (x, 0, 1)), -1 / (a + 1)**2)
    assert _same(definite_integral(log(1 - x) / x, (x, 0, 1)), -pi**2 / 6)
    assert _same(definite_integral((-log(x))**k, (x, 0, 1), k > -1), gamma(k + 1))
    assert _same(definite_integral(x**Rational(1, 3) / sqrt(-log(x)), (x, 0, 1)), sqrt(3 * pi) / 2)
    assert _same(definite_integral(x**k * (1 - x)**k, (x, 0, 1), k > -1), gamma(k + 1)**2 / gamma(2 * k + 2))
    assert _same(definite_integral(exp(-x**2) * log(x), (x, 0, oo)), -sqrt(pi) * (EulerGamma + 2 * log(2)) / 4)


def test_parameters_with_assumptions() -> None:
    assert _same(definite_integral(exp(-s * x) * sin(a * x) / x, (x, 0, oo)), atan(a / s))
    assert _same(definite_integral(exp(-a * x) * cos(k * x), (x, 0, oo), element(k, S.Reals)), a / (a**2 + k**2))
    value = definite_integral(exp(-a * x) * cos(k * x), (x, 0, oo))
    assert isinstance(value, Piecewise)


def test_sympy_fallback_is_checked_numerically() -> None:
    # an integral no method here handles goes to SymPy...
    assert definite_integral(DiracDelta(x - 1) * exp(-x), (x, 0, oo)) == exp(-1)
    # ...whose answer is checked: integrate(1/x, (x, -1, 2)) = log(2) + I*pi
    # would be accepted without the check (the quadrature cannot settle
    # the principal value, but the singularity inside the range stops the
    # fallback anyway)
    with configure(numerical_checks=False):
        assert definite_integral(1 / x, (x, -1, 2)).has(Integral)


def test_verify_numerically() -> None:
    assert verify_numerically(S.One, exp(-x), x, S.Zero, oo) is True
    assert verify_numerically(S(2), exp(-x), x, S.Zero, oo) is False
    assert verify_numerically(1 / a, exp(-a * x), x, S.Zero, oo) is True
    assert verify_numerically(1 / a**2, exp(-a * x), x, S.Zero, oo) is False
    # an oscillating integrand: the plain rules are not trusted, the
    # oscillatory quadrature (period by period) is
    assert verify_numerically(pi / 2, sin(x) / x, x, S.Zero, oo) is True
    assert verify_numerically(pi / 2, sin(x) / x, x, S(2), oo) is False
    assert verify_numerically(pi / 2 - Si(2), sin(x) / x, x, S(2), oo) is True


def test_wrong_types_are_rejected() -> None:
    raises(TypeError, lambda: untyped(definite_integral)([1], (x, 0, 1)))
    raises(TypeError, lambda: untyped(definite_integral)(exp(-x), (x, 0, [1])))


def test_complex_segments_go_to_sympy_and_are_checked() -> None:
    # a complex bound is the straight segment between the bounds, which
    # only SymPy's antiderivatives handle; the numerical check
    # parametrises the segment
    z = symbols('z')
    from sympy import I
    assert definite_integral(z**2, (z, -I, I)) == -2 * I / 3
    assert verify_numerically(-2 * I / 3, z**2, z, -I, I) is True
    # the bug: SymPy's integrate gives 1 + pi/2 + I + I*pi for the second
    # integral, off by 2*I*pi from the value 2.5708 - 2.1416*I of the
    # segment, which ends on the cut of the logarithm
    assert expand(definite_integral(log(z) / z**2, (z, -I, -1)) - (1 + pi/2 + I - I*pi)) == 0


def test_leaked_constants_are_rejected() -> None:
    # the bug: the creative telescoping route returned 16*I*C1/3 for the
    # inner integral of the ball volume, the constant of integration of
    # dsolve unresolved; a value with symbols absent from the input is
    # not an answer and the next method is tried
    from sympy_extras.integrals.regions_sympy import integrate_by_ranges
    y, z = symbols('y z')
    assert integrate_by_ranges(1, x**2 + y**2 + z**2 < 1) == 4 * pi / 3


def test_logarithms_of_negative_arguments_are_made_real() -> None:
    # the bug: SymPy's value I*c**2*(log(c**2) - log(-c**2)) of the area
    # of the disc of radius -c (c < 0) was kept as it was, and the region
    # integral then refined it to 0
    c = symbols('c')
    from sympy_extras.integrals.marichev_sympy import real_logarithms
    assert real_logarithms(I * c**2 * (log(c**2) - log(-c**2)), c < 0) == pi * c**2
    assert _same(definite_integral(2 * sqrt(c**2 - x**2), (x, c, -c), c < 0), pi * c**2)
    from sympy_extras.integrals.regions_sympy import integrate_by_ranges
    y = symbols('y')
    assert _same(integrate_by_ranges(1, x**2 + y**2 < c**2, [x, y], c < 0), pi * c**2)


def test_unconfirmed_fallback_answers_are_dropped() -> None:
    # the bug: integrate(log(z**I)**2, (z, 0, 1)) gives -2 from
    # log(z**I) = I*log(z), which fails below z = exp(-pi) (the principal
    # branch); the quadrature could not confirm it and the answer was
    # kept. Mathematica's NIntegrate disagrees with -2.
    z = symbols('z')
    with configure(numerical_checks=True):
        value = definite_integral(log(z**I)**2, (z, 0, 1))
    assert value != -2


def test_trigonometric_products_hyperbolic_and_polynomials() -> None:
    from sympy import sinh, cosh, laguerre, atanh
    # products and powers of sin and cos are written as sums (TR8)
    assert _same(definite_integral(exp(-a * x) * sin(x) * cos(x), (x, 0, oo)), 1 / (a**2 + 4))
    assert _same(definite_integral(exp(-a * x) * sin(x)**2, (x, 0, oo)), 2 / (a * (a**2 + 4)))
    # hyperbolic functions as exponentials, with the condition a > b
    assert _same(definite_integral(exp(-a * x) * sinh(b * x), (x, 0, oo), a > b), b / (a**2 - b**2))
    assert _same(definite_integral(exp(-x) * cosh(x / 2), (x, 0, oo)), Rational(4, 3))
    # orthogonal polynomials expanded: Integral(exp(-x) L_2(x)) = 0 (orthogonality to L_0)
    assert definite_integral(exp(-x) * laguerre(2, x), (x, 0, oo)) == 0
    # inverse hyperbolic functions as logarithms, and the log(1 - x) kernel on (0, 1)
    assert _same(definite_integral(x * atanh(x), (x, 0, 1)), S.Half)
    assert definite_integral(log(1 - x), (x, 0, 1)) == -1


def test_principal_values() -> None:
    # Cauchy principal values from the antiderivative, the symmetric
    # limits at the pole taken as one limit
    assert definite_integral(1 / x, (x, -1, 2), principal_value=True) == log(2)
    assert definite_integral(1 / (x - 1), (x, 0, 3), principal_value=True) == log(2)
    assert _same(definite_integral(x / (x**2 - 1), (x, 0, 2), principal_value=True), log(3) / 2)
    # a double pole has no principal value
    # a non-integrable singularity of one sign has no principal value: the
    # integral diverges to oo, which is what is reported
    assert definite_integral(1 / x**2, (x, -1, 1), principal_value=True) == oo
    # without the flag nothing is claimed
    assert definite_integral(1 / x, (x, -1, 2)).has(Integral)


def test_symbolic_endpoints() -> None:
    # symbolic endpoints go through the antiderivative with the limits
    # under the assumptions
    assert _same(definite_integral(exp(-x), (x, a, b)), exp(-a) - exp(-b))
    assert _same(definite_integral(1 / x, (x, a, b), a < b), log(b / a))
    assert _same(definite_integral(cos(x), (x, a, 2 * a)), sin(2 * a) - sin(a))


def test_equalities_among_the_assumptions_are_substituted() -> None:
    # the bug: Integral(sin(m x) sin(n x), (x, 0, 2 pi)) under Eq(n, m) came
    # out as -pi*m/(2*n) from the generic antiderivative sin((m - n) x)/(m - n)
    m, n = symbols('m n', integer=True)
    value = definite_integral(sin(m * x) * sin(n * x), (x, 0, 2 * pi), Eq(n, m))
    assert value.subs(m, 3) == pi


def test_sympy_internal_failures_are_contained() -> None:
    # SymPy 1.14 raises inside these: an AssertionError of the LRA solver
    # (lra_theory.py, a term without symbols) reached through ask, an
    # AttributeError of the cache wrapper of meijerint (a lazy exception
    # message) through integrate, a ZeroDivisionError of mpmath through
    # evalf; each was a crash of the driver
    from sympy import Heaviside
    T, w, u, v, n = symbols('T w u v n')
    value = definite_integral(sin(x)**2 / (sin(x) + cos(x)), (x, 0, pi / 2))
    assert verify_numerically(value, sin(x)**2 / (sin(x) + cos(x)), x, S.Zero, pi / 2) is not False
    value = definite_integral(cos(T + w) / (cos(T) / 2 + 1)**2, (T, 0, 2 * pi))
    assert _same(value, -8 * sqrt(3) * pi * cos(w) / 9) or value.has(Integral)
    definite_integral((-a + u)**n * exp(-u * v) * Heaviside(-a + u, 0), (u, 0, oo))


def test_nested_complex_powers_keep_their_branches() -> None:
    # the bug: (z**(I/2))**I substituted with a positive variable becomes
    # z**(-1/2) in SymPy, and the integral over (0, 1) came out as 2; on
    # the principal branches the integrand is exp(-2 pi) z**(-1/2) below
    # z = exp(-2 pi), and Mathematica's NIntegrate gives 1.9963
    z = symbols('z')
    value = definite_integral((z**(I / 2))**I, (z, 0, 1))
    assert value != 2


def test_argument_conditions_of_complex_scales_are_decided() -> None:
    # sympy-extras: |arg z| <= 2 pi holds for every z, |arg w**2| < pi
    # unless w is imaginary, |arg w| < pi/2 when Re w > 0; a disjunction
    # of settled alternatives is settled
    from sympy import arg, And, Or, true
    from sympy_extras.integrals.conditions_sympy import decide, real_form
    w = a + I * b
    assert real_form(Abs(arg(w**2)) < 2 * pi, ()) is true
    assert real_form(Abs(arg(w**2)) <= pi, ()) is true
    assert real_form(Abs(arg(w**2)) < pi, ()) is true
    assert real_form(Abs(arg(w)) < pi / 2, ()) is true
    assert real_form(Abs(arg(-w)) < pi / 2, ()) is S.false
    assert decide(And(Or(Abs(arg(w**2)) <= 2 * pi, Abs(arg(w**2)) < 2 * pi), Abs(arg(w)) < pi / 2), ()) is true
    # the three-kernel products through the exponential form
    value = definite_integral(exp(-a * x) * sin(b * x) * besselj(0, x), (x, 0, oo))
    assert value == I / (2 * sqrt((a + I * b)**2 + 1)) - I / (2 * sqrt((a - I * b)**2 + 1))
    # a divergent integral has no value, whatever ran before
    assert definite_integral(x**Rational(-3, 2) * exp(-x), (x, 0, oo)) == oo
    assert definite_integral(x**Rational(-3, 2) * exp(-x), (x, 0, oo), regularize=True) == -2 * sqrt(pi)


def test_summability_and_unsigned_infinities() -> None:
    # the summability keyword routes to the Abel, Cesaro or Gaussian means;
    # a value zoo or nan from a method is refused
    from sympy import airyai, zoo
    assert definite_integral(sin(x), (x, 0, oo), summability='abel') == 1
    assert definite_integral(x * sin(x), (x, 0, oo), summability='cesaro') == 0
    assert definite_integral(sin(x)**2, (x, 0, oo), summability='abel') == Integral(sin(x)**2, (x, 0, oo))
    assert definite_integral(exp(-x), (x, 0, oo), summability='gaussian') == 1
    raises(ValueError, lambda: definite_integral(sin(x), (x, 0, oo), summability='borel'))
    value = definite_integral(airyai(x)**2, (x, 0, oo))
    assert value != zoo and not value.has(zoo)


def test_sums_are_integrated_term_by_term() -> None:
    # the antiderivative SymPy finds for the difference of the two arcs is
    # a complex Piecewise whose branches give nan at the endpoints, and no
    # other method takes a sum of two distinct radicals; each term is
    # elementary, and the slice of the union of two discs between their
    # intersection points is exactly this integrand
    g = sqrt(x) * sqrt(2 - x) - sqrt(1 - x) * sqrt(x + 1)
    assert _same(definite_integral(g, (x, S.Half, 1)), sqrt(3) / 4 - pi / 12)
    assert _same(definite_integral(sqrt(x) * sqrt(2 - x) + sqrt(1 - x) * sqrt(x + 1), (x, S.Half, 1)), pi / 4)
    # a product which expands to a few terms
    assert _same(definite_integral((sqrt(x) + sqrt(1 - x))**2, (x, 0, 1)), 1 + pi / 4)
    # terms which diverge separately and cancel in the sum give no
    # termwise value; the whole integrand still has one
    integrator = native_definite._Integrator(())
    assert integrator._termwise(_core(1 / x - 1 / (x + x**2)), _core_symbol(x), _core(0), _core(1), 0) is None
    assert definite_integral(1 / x - 1 / (x + x**2), (x, 0, 1)) == log(2)


def test_sampling_under_irrational_bounds() -> None:
    # the bug: sample_values had no point for x > -sqrt(2)/2 (the solver
    # takes rational coefficients), verify_numerically reported nothing
    # and the driver rejected a correct value
    import random
    from sympy_extras.integrals.conditions_sympy import sample_values, _rational_relation
    values = sample_values([x], [x > -sqrt(2) / 2, x < 0], random.Random(0))
    assert values is not None and -sqrt(2) / 2 < values[x] < 0
    from sympy import Gt
    rewritten = _rational_relation(x > -sqrt(2) / 2)
    assert isinstance(rewritten, Gt) and rewritten.rhs.is_rational and rewritten.rhs > -sqrt(2) / 2
    assert _rational_relation(x < 1) == (x < 1)


def test_powers_and_logarithms_split_by_the_signs_of_their_factors() -> None:
    # (u v)**r = u**r v**r and log(u v) = log(u) + log(v) for u > 0 on the
    # piece: the square roots of squares (Maxima's test suite), the
    # trigonometric squares, the logarithm of a product
    assert _same(definite_integral((1 - cos(x))**Rational(3, 2), (x, 0, 2 * pi)), 16 * sqrt(2) / 3)
    cardioid = a**2 * (1 - cos(t))**2 * sqrt(a**2 * (1 - cos(t))**2 + a**2 * sin(t)**2)
    assert _same(definite_integral(cardioid, (t, 0, 2 * pi)), 256 * a**3 / 15)
    assert definite_integral(sqrt(tan(x)**2 + 1) * sin(x), (x, 0, pi / 3)) == log(2)
    assert definite_integral(sqrt(x**2 + 2 * x + 1) / x, (x, 1, E)) == E
    assert definite_integral(sqrt(x**2 + 2 * x + 1) / x, (x, -E, -1)) == 2 - E
    assert _same(definite_integral(sqrt(x - 2 + 1 / x), (x, 0, 2)), 2 * (4 - sqrt(2)) / 3)
    assert _same(definite_integral(sqrt(1 + (x - 474)**2 / (107669 - (x - 474)**2)), (x, 181, 474)),
                 sqrt(107669) * asin(293 / sqrt(107669)))
    assert _same(definite_integral(log(sin(x) / x), (x, 0, pi / 2)), pi * (1 - log(pi)) / 2)
    assert _same(definite_integral(log(x**2) / sqrt(1 - x**2), (x, -1, 1)), -2 * pi * log(2))
    assert _same(definite_integral((x - x**2)**k, (x, 0, 1), k > -1), gamma(k + 1)**2 / gamma(2 * k + 2))
    # a factor of unknown sign stays in the remainder: nothing is claimed
    integrator = native_definite._Integrator(None)
    piece = integrator._branch(_core(sqrt((x - k) * x)), _core_symbol(x), _core(2), _core(3), frozenset(), True)
    assert piece is not None and sympy_expr(piece) == sqrt(x) * sqrt(x - k)
    piece = integrator._branch(_core(log(x**2 * (x - 1))), _core_symbol(x), _core(0), _core(1), frozenset(), True)
    assert piece is not None and sympy_expr(piece) == 2 * log(x) + log(1 - x) + log(-1)


def test_exponentials_are_combined() -> None:
    # the bug: exp(-a t) exp(-s t) went through Parseval's formula as two
    # kernels, with the condition a > 0 instead of a + s > 0
    assert definite_integral(exp(-k * t) * exp(-s * t), (t, 0, oo), k + s > 0) == 1 / (k + s)
    found = definite_integral(t**(a - 1) * exp(-k * t) * exp(-s * t), (t, 0, oo), k + s > 0)
    assert found == gamma(a) / (k + s)**a
    assert definite_integral((exp(4 * x) - exp(-4 * x))**2, (x, 0, 1)) == sinh(8) / 4 - 2


def test_oscillatory_tails_are_verified() -> None:
    # sin(x)/x over (2, oo): the antiderivative is Si, and the numerical
    # check needs the oscillatory quadrature
    assert definite_integral(sin(x) / x, (x, 2, oo)) == pi / 2 - Si(2)
    # the series route summed a wrong formal power series of SymPy for
    # 1/(x**2 + x + 1) to log(4) - 1 (HOL-Py's euler_log_sin06)
    assert _same(definite_integral((1 - x) / (x**2 + x + 1), (x, 0, 1)), sqrt(3) * pi / 6 - log(3) / 2)


def test_the_antiderivative_route_takes_the_verified_methods() -> None:
    # 1/(cosh(n t)**2 + 1): the Risch port gives up and integrate answers a
    # Piecewise in tanh; the trigonometric integrator has a logarithmic
    # form, which checks under n > 0 (HOL-Py's Chapter3Practice)
    n = symbols('n')
    value = definite_integral(1 / (cosh(n * t)**2 + 1), (t, 0, 1), n > 0)
    assert not value.has(Integral) and verify_numerically(value, 1 / (cosh(n * t)**2 + 1), t, S.Zero, S.One, n > 0)
    # the common factor of the denominator comes out before the constants:
    # log(t + 1)/(a**2 t**2 + a**2) is log(t + 1)/(t**2 + 1) over a**2
    # (HOL-Py's trick2e)
    assert _same(definite_integral(log(a + t) / (a**2 + t**2), (t, 0, a)), pi * (2 * log(a) + log(2)) / (8 * a))


def test_periodic_laplace_rule_with_a_symbolic_frequency() -> None:
    # the period 2 pi/Abs(k) of Abs(sin(k t)) under k > 0, and the condition
    # Abs(arg(s/k + I)) < pi/2 of the pieces decided by the real part s/k
    from sympy import coth
    from sympy_extras.integrals.conditions_sympy import decide
    assert decide((Abs(arg(I + s / k)) < pi / 2) & (Abs(arg(-I + s / k)) < pi / 2), [s > 0, k > 0]) is S.true
    value = definite_integral(exp(-s * t) * Abs(sin(k * t)), (t, 0, oo), k > 0)
    assert _same(value, k * coth(pi * s / (2 * k)) / (k**2 + s**2))


def test_mellin_conditions_on_combined_exponentials_and_two_scales() -> None:
    # the expanded form kept exp(-(a + s)*t) whole (Mathematica:
    # s/(a + s)**(3/2) under a + s > 0, no condition on a)
    from sympy import N, acosh, besselk
    from sympy_extras.integrals.conditions_sympy import decide
    value = definite_integral((1 - 2 * k * t) * exp(-k * t) * exp(-s * t) / (sqrt(pi) * sqrt(t)), (t, 0, oo), k + s > 0)
    assert _same(value, s / (k + s)**Rational(3, 2))
    # an alternative which is a conjunction is settled (the conditions of
    # Parseval's formula on two scales)
    condition = ((Abs(arg(k)) <= pi / 2) & (Abs(arg(s)) < pi / 2)) | ((Abs(arg(s)) <= pi / 2) & (Abs(arg(k)) < pi / 2))
    assert decide(condition, [k > 0, s > k]) is S.true
    value = definite_integral(exp(-s * t) * besselk(0, k * t), (t, 0, oo), [k > 0, s > k])
    assert not value.has(Piecewise)
    assert verify_numerically(value, exp(-s * t) * besselk(0, k * t), t, S.Zero, oo, [k > 0, s > k]) is True
    # (the value is now written with atanh(sqrt(s**2 - k**2)/s), which simplify does not turn into
    # acosh: atanh(sqrt(3)/2) = acosh(2) = log(2 + sqrt(3)), compared to 30 digits)
    assert abs(complex(N(value.subs({k: 1, s: 2}) - acosh(2) / sqrt(3), 40))) < 1e-30



def test_sums_of_sines_as_products_and_radical_factors_of_logarithms() -> None:
    # (sin(19x) + sin(20x))/(cos(19x) + cos(20x)) is tan(39x/2) by the
    # sum-to-product formulas (HOL-Py's MIT 2019; Mathematica agrees with
    # the recorded value)
    f = (sin(19 * x) + sin(20 * x)) / (cos(19 * x) + cos(20 * x))
    assert _same(definite_integral(f, (x, 0, pi / 100)), -2 * log(cos(39 * pi / 200)) / 39)
    # log(1/cos(x)) is -log(cos(x)) on (0, pi/2), and -log(sqrt(1 - u)) after
    # the Beta substitution is -log(1 - u)/2: the radical factor of the
    # argument keeps its exponent (HOL-Py's LogFunction02; Mathematica: pi**2/24)
    assert _same(definite_integral(log(1 / cos(x)) * cos(x) / sin(x), (x, 0, pi / 2)), pi**2 / 24)



def test_finite_parts_of_integrals_which_diverge_to_infinity() -> None:
    # the bug: since the divergences to a signed infinity are reported
    # (b1298b2), the infinite value of the pieces was returned before the
    # finite part which was asked for: oo for the first one
    assert definite_integral(1 / x**2, (x, -1, 1), finite_part=True) == -2
    assert definite_integral(1 / x**2, (x, -1, 1)) == oo
    assert definite_integral(1 / (x - 1)**3, (x, 0, 3), finite_part=True) == Rational(3, 8)
    assert definite_integral(1 / x, (x, -1, 2), principal_value=True) == log(2)
    # no principal value: the divergence is still reported
    assert definite_integral(1 / (x - 1)**2, (x, 0, 3), principal_value=True) == oo


def test_divergence_to_a_signed_infinity() -> None:
    # an infinite one-sided limit of the antiderivative at an endpoint or
    # a singularity, of one sign: the integral diverges to it (Maxima's
    # rtestint answers "divergent" for these)
    assert definite_integral(1 / x, (x, 0, 1)) == oo
    assert definite_integral(-1 / x, (x, 0, 1)) == -oo
    assert definite_integral(x**-2, (x, -1, 1)) == oo
    assert definite_integral(x**-2, (x, 0, oo)) == oo
    assert definite_integral(exp(x), (x, 0, oo)) == oo
    assert definite_integral(1 / (x + 1), (x, 0, oo)) == oo
    assert definite_integral(x / (x**2 + 1), (x, 0, oo)) == oo
    # SymPy's limit of the antiderivative of x*Shi(x) at oo is -oo where the
    # function grows like x*exp(x)/4: the sign of the integrand near the
    # point refuses the claim (the census: Reduce's defint 28 came out -oo)
    from sympy import Shi
    assert definite_integral(x * Shi(x), (x, 0, oo)) != -oo
    # infinities of both signs, and an oscillation: unevaluated
    assert definite_integral(1 / x, (x, -1, 1)).has(Integral)
    assert definite_integral(cos(x), (x, 0, oo)).has(Integral)
    assert definite_integral(sin(x) + cos(x), (x, 0, oo)).has(Integral)



def test_sums_whose_terms_diverge_separately_are_regularised() -> None:
    # Maxima's specint 45: each term is t**(-3/2) at 0, the difference is
    # not; the Riesz regularisation of each Mellin transform gives
    # gamma(-1/2) times a power, and the sum is checked numerically
    f = (exp(-b * t) - exp(-a * t)) * exp(-s * t) / (2 * sqrt(pi) * sqrt(t**3))
    assert _same(definite_integral(f, (t, 0, oo)), sqrt(a + s) - sqrt(b + s))
    # a sum which diverges as a whole is not regularised (the check fails):
    # it diverges to oo, which is what is reported
    assert definite_integral((exp(-a * t) + exp(-b * t)) / t**2, (t, 0, oo)) == oo
    # specint 18: the three exponentials, each combined with exp(-s*t) in
    # the expanded form, under a + s > 0 and the like only
    c = symbols('c')
    f = ((-a + c) * exp(-b * t) + (a - b) * exp(-c * t) + (b - c) * exp(-a * t)) * exp(-s * t) / ((-a + b) * (-a + c) * (b - c))
    value = definite_integral(f, (t, 0, oo), c + s > 0)
    assert not value.has(Piecewise) and _same(value, 1 / ((a + s) * (b + s) * (c + s)))



def test_laplace_transforms_of_laguerre_polynomials_of_symbolic_degree() -> None:
    # Maxima's specint 42: laguerre(n, t) is exp(t)*1F1(n + 1; 1; -t) by
    # Kummer's transformation, and the confluent kernel of the Mellin table
    # gives (s - 1)**n/s**(n + 1) for s > 1 (Mathematica agrees)
    from sympy import laguerre
    n = symbols('n', positive=True)
    value = definite_integral(exp(-s * t) * laguerre(n, t), (t, 0, oo), s > 1)
    assert _same(value.subs({n: 3, s: 5}), Rational(4**3, 5**4))
    assert _same(value.subs({n: Rational(5, 2), s: 3}), (2**Rational(5, 2)) / 3**Rational(7, 2))



def test_powers_of_log_of_one_minus_x_are_derivatives_of_the_beta_exponent() -> None:
    # Maxima's rtestint 206 (Mathematica: (12135541 - 200 pi**2 (3739 + 30 pi**2)
    # - 3384000 zeta(3))/16200000), and the simplest cases
    from sympy import zeta
    assert _same(definite_integral(t * (1 - t) * log(1 - t), (t, 0, 1)), -Rational(5, 36))
    assert _same(definite_integral(log(1 - t)**2, (t, 0, 1)), 2)
    assert _same(definite_integral(log(t) * log(1 - t), (t, 0, 1)), 2 - pi**2 / 6)
    value = definite_integral(t**2 * (1 - t)**2 * log(t)**2 * log(1 - t)**2, (t, 0, 1))
    assert _same(value, (12135541 - 200 * pi**2 * (3739 + 30 * pi**2) - 3384000 * zeta(3)) / 16200000)



def test_laplace_transforms_of_hermite_polynomials_of_symbolic_degree() -> None:
    # Maxima's specint 64 and 65: hermite(2n, sqrt(t))/sqrt(t) and
    # hermite(2n + 1, sqrt(t)) through Kummer's function; the values at
    # integer degrees agree with the direct transforms
    from sympy import hermite
    n = symbols('n', integer=True, positive=True)
    # the parity of the degree must be known: hermite(m, u) with a plain
    # symbol m is left alone (the census's specint 105 came out wrong when
    # it was read as an even degree)
    m = symbols('m', positive=True)
    assert definite_integral(exp(-s * t) * hermite(m, sqrt(t)) / sqrt(t), (t, 0, oo), s > 1).has(Integral)
    even = definite_integral(exp(-s * t) * hermite(2 * n, sqrt(t)) / sqrt(t), (t, 0, oo), s > 1)
    assert not even.has(Integral, Piecewise)
    for degree in (1, 2):
        direct = definite_integral(exp(-s * t) * hermite(2 * degree, sqrt(t)) / sqrt(t), (t, 0, oo))
        assert _same(even.subs(n, degree), direct), degree
    odd = definite_integral(exp(-s * t) * hermite(2 * n + 1, sqrt(t)), (t, 0, oo), s > 1)
    assert not odd.has(Integral, Piecewise)
    direct = definite_integral(exp(-s * t) * hermite(3, sqrt(t)), (t, 0, oo))
    assert _same(odd.subs(n, 1), direct)


def test_constants_over_infinite_ranges_diverge_to_their_infinity() -> None:
    assert definite_integral(1, (x, 0, oo)) == oo
    assert definite_integral(-2, (x, -oo, 3)) == -oo
    assert definite_integral(a, (x, -oo, oo)) == oo
    assert definite_integral(k, (x, 0, oo)) == Integral(k, (x, 0, oo))


def test_divergence_from_the_leading_term_at_an_end() -> None:
    # -sin(z)*tan(z)*csc(z - 1) over (0, 1) is sin(1)*tan(1)/(1 - z) near
    # 1 (FriCAS's in1214a); the rational antiderivative with the
    # constants sin(1), cos(1) was out of reach
    from sympy import csc, cot
    z = symbols('z', real=True)
    assert definite_integral(-sin(z) * tan(z) * csc(z - 1), (z, 0, 1)) == oo
    assert definite_integral(-sin(z)**2 * cot(z - 1), (z, 0, 1)) == oo
    assert definite_integral(sin(x) / x**3, (x, -1, 1)) == oo
    assert definite_integral(1 / (x - 1)**2, (x, 0, 1)) == oo
    # opposite infinities at the two sides: the principal value's question
    assert definite_integral(1 / x, (x, -1, 1)) == Integral(1 / x, (x, -1, 1))
    assert definite_integral(1 / (x**2 - 1), (x, 0, 2)) == Integral(1 / (x**2 - 1), (x, 0, 2))
    # integrable ends are untouched
    assert definite_integral(log(x), (x, 0, 1)) == -1
    assert definite_integral(x**Rational(-4, 5), (x, 0, 1)) == 5


def test_radicals_of_polynomials_made_the_variable() -> None:
    # u = sqrt(z**2 - 1): z*sqrt(sqrt(z**2 - 1) + 1) is u*sqrt(u + 1)
    # (FriCAS's in295ba); u = sqrt(z) for log(1 - z)*atanh(sqrt(z)) (in1314a),
    # u = z**(1/3) for z**(1/3)/(z**2 + 1)
    from sympy import atanh
    z = symbols('z', real=True)
    assert _same(definite_integral(z * sqrt(sqrt(z**2 - 1) + 1), (z, 1, sqrt(2))), 4 * (1 + sqrt(2)) / 15)
    assert _same(definite_integral(log(1 - z) * atanh(sqrt(z)), (z, 0, 1)), log(4) - 3)
    value = definite_integral(z**Rational(1, 3) / (z**2 + 1), (z, 0, 8))
    assert not value.has(Integral) and verify_numerically(value, z**Rational(1, 3) / (z**2 + 1), z, S.Zero, S(8)) is True
    # the Euler substitutions in the definite route (Maxima's rtest_integrate
    # 854 and 856, FriCAS's in1186a)
    for f, lo, hi in ((1 / ((x + 3) * sqrt(x**2 - 1)), S(-5), S(-4)), (1 / ((x + 3) * sqrt(x**2 - 1)), S(2), S(3)),
                      (sqrt(x**2 + x) / (x**2 + 1)**2, S.Zero, S.One)):
        value = definite_integral(f, (x, lo, hi))
        assert not value.has(Integral) and verify_numerically(value, f, x, lo, hi) is True, f


def test_tangent_and_weierstrass_substitutions() -> None:
    # sqrt(tan(x)) over (0, pi/2) is sqrt(t)/(1 + t**2) over (0, oo);
    # sqrt(tan(x) + sec(x))*sec(x) over (0, pi/4) is 2/(sqrt(1 + t)*(1 - t)**(3/2))
    # over (0, sqrt(2) - 1) for t = tan(x/2): 2*sqrt(1 + sqrt(2)) - 2
    from sympy import sec
    assert _same(definite_integral(sqrt(tan(x)), (x, 0, pi / 2)), sqrt(2) * pi / 2)
    value = definite_integral(sqrt(tan(x) + sec(x)) * sec(x), (x, 0, pi / 4))
    assert not value.has(Integral) and abs(value.evalf(20) - (2 * sqrt(1 + sqrt(2)) - 2).evalf(20)) < 1e-15
    value = definite_integral(sin(x)**2 * sqrt(tan(x)), (x, 0, 1))
    assert not value.has(Integral) and verify_numerically(value, sin(x)**2 * sqrt(tan(x)), x, S.Zero, S.One) is True


def test_the_incomplete_gamma_function_by_the_exponential_substitution() -> None:
    # exp(-a*exp(-u))*exp(-u*v) over (0, oo) is lowergamma(v, a)/a**v for
    # t = exp(-u) (Maxima's laplace 42): the nested exponential follows the
    # inner one, and exp(v*log(t)) is written t**v
    from sympy import lowergamma
    v = symbols('v', positive=True)
    u = symbols('u', real=True)
    assert _same(definite_integral(exp(-a * exp(-u)) * exp(-u * v), (u, 0, oo)), lowergamma(v, a) / a**v)


def test_the_simplification_of_an_answer_of_integrate_is_checked() -> None:
    # integrate gives 6*log(-exp_polar(I*pi)) + 17*exp(-1) - 6*Ei(exp_polar(I*pi)) + 6*I*pi
    # for u**3*exp(-u)*log(u) over (1, oo), right numerically; the tidied
    # form turned the first term into 2*I*pi
    u = symbols('u', real=True)
    value = definite_integral(u**3 * exp(-u) * log(u), (u, 1, oo))
    assert abs(complex(value.evalf(20)) - 7.5702541062876) < 1e-10


def test_laplace_transforms_over_a_shifted_range_from_the_table() -> None:
    # Maxima's specint 137, 110, 113 and 115: the Heaviside function cuts
    # the range at k, where the table's entries over (k, oo) match
    from sympy import besselk, besseli
    nu = symbols('nu', positive=True)
    H = Heaviside(t - k, 0)
    assert definite_integral(exp(-s * t) * H / sqrt(t**2 - k**2), (t, 0, oo), k > 0) == besselk(0, k * s)
    assert _same(definite_integral(exp(-s * t) * H * besselj(0, a * sqrt(t**2 - k**2)), (t, 0, oo), k > 0),
                 exp(-k * sqrt(a**2 + s**2)) / sqrt(a**2 + s**2))
    assert _same(definite_integral(a * k * exp(-s * t) * H * besselj(1, a * sqrt(t**2 - k**2)) / sqrt(t**2 - k**2),
                                   (t, 0, oo), k > 0),
                 exp(-k * s) - exp(-k * sqrt(a**2 + s**2)))
    value = definite_integral(((t - k) / (t + k))**(nu / 2) * exp(-s * t) * H * besselj(nu, a * sqrt(t**2 - k**2)),
                              (t, 0, oo), k > 0)
    assert _same(value, a**nu * exp(-k * sqrt(a**2 + s**2)) / (sqrt(a**2 + s**2) * (s + sqrt(a**2 + s**2))**nu))
    # I_0 needs s > a
    value = definite_integral(exp(-s * t) * H * besseli(0, a * sqrt(t**2 - k**2)), (t, 0, oo), (k > 0) & (s > a))
    assert _same(value, exp(-k * sqrt(s**2 - a**2)) / sqrt(s**2 - a**2))


def test_laplace_transforms_of_the_error_function_from_the_table() -> None:
    # Maxima's specint 106, 107, 108 (Abramowitz and Stegun 29.3.82, 83,
    # 89; checked in Mathematica): the sums term by term from the table,
    # the constant exp(a*k) kept out of the combined exponential
    from sympy import erfc
    part = exp(a * k) * exp(a**2 * t) * erfc(a * sqrt(t) + k / (2 * sqrt(t)))
    assert _same(definite_integral(part * exp(-s * t), (t, 0, oo), k > 0),
                 exp(-k * sqrt(s)) / (sqrt(s) * (a + sqrt(s))))
    assert _same(definite_integral((erfc(k / (2 * sqrt(t))) - part) * exp(-s * t), (t, 0, oo), k > 0),
                 a * exp(-k * sqrt(s)) / (s * (a + sqrt(s))))
    gaussian = exp(-k**2 / (4 * t)) / (sqrt(pi) * sqrt(t))
    assert _same(definite_integral((gaussian - a * part) * exp(-s * t), (t, 0, oo), k > 0),
                 exp(-k * sqrt(s)) / (a + sqrt(s)))
    # the completed square: besselj(0, a*sqrt(t**2 + 2*k*t)) is
    # besselj(0, a*sqrt(u**2 - k**2)) for u = t + k over (k, oo) (specint 112)
    value = definite_integral(exp(-s * t) * besselj(0, a * sqrt(t**2 + 2 * k * t)), (t, 0, oo), k > 0)
    assert _same(value, exp(k * (s - sqrt(a**2 + s**2))) / sqrt(a**2 + s**2))


def test_a_nested_power_of_a_symbolic_exponent_is_not_flattened() -> None:
    # (cos(z)**a)**(1/a) over (0, pi) is cos(z) only for |a| <= 1: the
    # Weierstrass route flattened ((-sin(x))**a)**(1/a) to -sin(x) and gave
    # 0 for every a (Mathematica: 0.63... at a = 24/5)
    from sympy import cos
    z, a_ = symbols('z a')
    value = definite_integral((cos(z)**a_)**(1 / a_), (z, 0, pi))
    assert value != 0


def test_fresnel_type_integrals_and_ahmeds_integral() -> None:
    assert _same(definite_integral(exp(-I * x**2), (x, 0, oo)), sqrt(pi) * exp(-I * pi / 4) / 2)
    assert _same(definite_integral(exp(-I * x**3), (x, 0, oo)), gamma(Rational(4, 3)) * exp(-I * pi / 6))
    assert definite_integral(atan(sqrt(x**2 + 2)) / ((x**2 + 1) * sqrt(x**2 + 2)), (x, 0, 1)) == 5 * pi**2 / 96


def test_the_last_gaps_of_the_census() -> None:
    # atan(u) + atan(1/u) is pi/2 for u > 0 (Maxima's rtestint 75)
    assert definite_integral((atan(x**Rational(-1, 3)) + atan(x**Rational(1, 3))) * log(x) / (x**2 + 1),
                             (x, 0, oo)) == 0
    # the parameter's cosh as an exponential made a positive symbol, the
    # rational function integrated by residues (HOL-Py's partialFraction 1)
    assert _same(definite_integral(1 / (x**4 + 2 * x**2 * cosh(2 * a) + 1), (x, 0, oo)), pi / (4 * cosh(a)))
    plain = symbols('c')
    value = definite_integral(1 / (x**4 + 2 * x**2 * cosh(2 * plain) + 1), (x, 0, oo))
    assert isinstance(value, Piecewise) and value.args[0].args[1] == element(plain, S.Reals)
    # Wester's problem 30: the Euler-constant integrals, x = exp(-u) and the
    # transforms summed with zeta expanded about 1
    assert definite_integral(-log(log(1 / t)) + 1 / log(t) + 1 / (1 - t), (t, 0, 1)) == 2 * EulerGamma
    assert definite_integral(1 / (exp(x) - 1) - exp(-x) / x, (x, 0, oo)) == EulerGamma
    assert definite_integral(1 / (exp(x) - 1) + exp(-x) / x, (x, 0, oo)) == oo


def test_a_hidden_zero_next_to_a_branch_cut() -> None:
    # the bug (issue #65): SymPy's integrate gives this integral a value off
    # by -2*I*pi, with the logarithm of -2*sqrt(2) - 2*sqrt(z) where z is an
    # exact zero that evalf gives a rounding error of either sign: at twenty
    # digits the wrong value evaluated to the right one and passed the
    # numerical check (then simplification showed what it was), in the runs
    # in which the time limits let SymPy's answer through
    from sympy_extras._numeric_sympy import reliable_form
    f = x / 2 + sqrt(x**2 + 8) / 2 - sqrt(x**2 + 4 * x + 2)
    lower, upper = -2 + sqrt(2), Rational(2, 3) - sqrt(10) / 3
    z = -6 + (-2 + sqrt(2))**2 + 4 * sqrt(2)
    right = as_expr(definite_integral(f, (x, lower, upper)))
    assert not right.has(Integral) and abs(complex(right.evalf(20)) - 0.13532790340124318) < 1e-14
    wrong = right + 2 * log(-2 * sqrt(2) - 2 * sqrt(z), evaluate=False) - 2 * log(2 * sqrt(2)) + 2 * I * pi
    assert verify_numerically(wrong, as_expr(f), x, as_expr(lower), as_expr(upper)) is False
    assert verify_numerically(right, as_expr(f), x, as_expr(lower), as_expr(upper)) is True
    assert reliable_form(as_expr(sqrt(z) + 1)) == 1
    # a sum without a significant digit which is not decided: nothing is checked
    assert reliable_form(as_expr(sqrt(sin(1)**2 + cos(1)**2 - 1) + 1)) is None
    # but a value which is itself zero is not exposed to a branch cut (the
    # first version refused asin(-1) + pi/2 with the -1 a CRootOf, the area of
    # a disk left of x = a at the sample a = -sqrt(2), and the parametric
    # area was lost)
    from sympy import CRootOf
    root = CRootOf(x**2 - 2, 0)
    assert reliable_form(as_expr(asin(sqrt(2) * root / 2) + pi / 2)) is not None


def test_the_last_simplification_is_checked(monkeypatch: object) -> None:
    # the value of definite_integral went through tidy after its check
    # against the quadrature, and the tidied form was returned unchecked: a
    # tidy which changes the value (this one adds 1) must not be believed
    import pytest
    from sympy_extras.assumptions.ask import Assumptions
    from sympy_extras.core.expr import Expr
    from sympy_extras.core.logic import Boolean, true
    # the face runs the native checked_tidy, which calls the native tidy
    from sympy_extras.integrals import marichev
    from sympy_extras.integrals.marichev import SharedTime
    assert isinstance(monkeypatch, pytest.MonkeyPatch)

    def wrong(value: Expr, assumptions: Assumptions = None, condition: Boolean = true,
              shared: Optional[SharedTime] = None) -> Expr:
        return value + 1

    monkeypatch.setattr(marichev, 'tidy', wrong)
    assert definite_integral(x**2, (x, 0, a)) == a**3 / 3
    assert definite_integral(1 / (x**2 + a**2), (x, -oo, oo)) == pi / a
    assert definite_integral(x**2, (x, 0, 3)) == 9
    with configure(numerical_checks=False):
        assert definite_integral(x**2, (x, 0, a)) == a**3 / 3 + 1


def _cases_agree_with_quadrature(f: ExprLike, limits: tuple[Symbol, ExprLike, ExprLike],
                                 assumptions: Assumptions = None, samples: int = 20,
                                 integrals: int = 3) -> list[tuple[Expr, Boolean]]:
    """The evaluated branches of the ``Piecewise`` returned by
    ``definite_integral`` (those without the unevaluated integral), each
    with the condition under which it is taken (its own and the negation
    of the earlier ones), or the value alone, each checked at ``samples``
    random rational values of the parameters within its condition and the
    assumptions: the value there, through ``reliable_value``, agrees with
    mpmath's quadrature of the integrand on the numeric range, and at the
    first ``integrals`` samples with ``definite_integral`` on that
    range."""
    from sympy_extras._numeric_sympy import reliable_value
    variable, lower, upper = limits[0], as_expr(limits[1]), as_expr(limits[2])
    f_ = as_expr(f)
    value = definite_integral(f_, limits, assumptions)
    branches: list[tuple[Expr, Boolean]] = []
    if isinstance(value, Piecewise):
        earlier: list[Boolean] = []
        for pair in value.args:
            branch, condition = as_expr(pair.args[0]), as_boolean(pair.args[1])
            if not branch.has(Integral):
                branches.append((branch, as_boolean(And(condition, *[Not(c) for c in earlier]))))
            earlier.append(condition)
    else:
        branches.append((as_expr(value), as_boolean(True)))
    assert branches
    facts: list[Boolean] = []
    if isinstance(assumptions, (Basic, bool)):
        facts.append(as_boolean(assumptions))
    elif assumptions is not None:
        facts.extend(as_boolean(item) for item in assumptions)
    parameters = sorted_symbols((free_symbols(f_) | free_symbols(lower) | free_symbols(upper)) - {variable})
    rng = random.Random(str((f_, limits, assumptions)))
    for branch, condition in branches:
        assert not branch.has(Integral, Piecewise)
        checked = 0
        for _ in range(5000):
            values: dict[Symbol, Expr] = {p: Rational(rng.randint(-40, 40), rng.randint(1, 8)) for p in parameters}
            if not all(as_boolean(fact.xreplace(values)) is S.true for fact in facts + [condition]):
                continue
            numeric, lo, hi = as_expr(f_.xreplace(values)), as_expr(lower.xreplace(values)), as_expr(upper.xreplace(values))
            ours = reliable_value(branch, 20, values)
            assert ours is not None, (branch, values)
            # the quadrature, which cannot resolve a kink inside the range
            # (its rules disagree on Abs(x) over (-10, 3/8)), and then the
            # integral on the numeric range, split there
            references: list[complex] = []
            expected = _quadrature(numeric, variable, lo, hi)
            if expected is not None:
                references.append(expected)
            if checked < integrals or expected is None:
                direct = reliable_value(as_expr(definite_integral(numeric, (variable, lo, hi))), 20)
                assert direct is not None, (numeric, lo, hi)
                references.append(complex(direct))
            for reference in references:
                assert abs(complex(ours) - reference) <= 1e-8 * (1 + abs(reference)), (branch, values, ours, reference)
            checked += 1
            if checked == samples:
                break
        assert checked == samples, (branch, condition, checked)
    return branches


def test_singularities_whose_position_depends_on_the_parameters() -> None:
    # the bug: 1/x over (p, q) for plain p and q came out as -log(p) + log(q),
    # SymPy's answer checked at positive samples of p and q only, where the
    # integral diverges for p < 0 < q: the value holds when 0 is not between
    # the endpoints, and that condition is reported
    p, q, c = symbols('p q c')
    value = definite_integral(1 / x, (x, p, q))
    assert isinstance(value, Piecewise) and value.args[-1].args[0] == Integral(1 / x, (x, p, q))
    branches = _cases_agree_with_quadrature(1 / x, (x, p, q))
    assert len(branches) == 1
    condition = branches[0][1]
    assert condition.subs({p: 1, q: 2}) is S.true and condition.subs({p: -2, q: -1}) is S.true
    assert condition.subs({p: 2, q: 1}) is S.true
    assert condition.subs({p: -1, q: 2}) is S.false and condition.subs({p: 2, q: -1}) is S.false
    assert condition.subs({p: 0, q: 2}) is S.false
    # the condition proved by the assumptions: the value alone
    assert definite_integral(1 / x, (x, p, q), (p > 0) & (q > p)) == -log(p) + log(q)
    # the same bug with the singularity moving: 1/(x - c) over (0, 1) came
    # out as -log(-c) + log(1 - c) for a plain c, which diverges for
    # 0 <= c <= 1
    value = definite_integral(1 / (x - c), (x, 0, 1))
    assert isinstance(value, Piecewise) and value.args[-1].args[0] == Integral(1 / (x - c), (x, 0, 1))
    branches = _cases_agree_with_quadrature(1 / (x - c), (x, 0, 1))
    assert len(branches) == 1
    condition = branches[0][1]
    assert condition.subs(c, -1) is S.true and condition.subs(c, 2) is S.true
    for inside in (0, S.Half, 1):
        assert condition.subs(c, inside) is S.false


def test_the_cases_of_two_singularities_against_the_endpoints() -> None:
    # the bug: 1/(x**2 - 1) over (p, q) with q > p was left unevaluated,
    # the singularities at -1 and 1 not placed against symbolic endpoints;
    # the finite cases are the endpoints both below -1, both between -1
    # and 1, or both above 1, the others divergent
    p, q = symbols('p q')
    branches = _cases_agree_with_quadrature(1 / (x**2 - 1), (x, p, q), q > p)
    condition = Or(*[c for _, c in branches])
    for finite in ((2, 3), (-S.Half, S.Half), (-3, -2), (Rational(3, 2), 10)):
        assert condition.subs({p: finite[0], q: finite[1]}) is S.true, finite
    for divergent in ((0, 2), (-2, 0), (-2, 2), (-1, 0), (0, 1), (1, 2), (-3, -1)):
        assert condition.subs({p: divergent[0], q: divergent[1]}) is S.false, divergent


def test_a_kink_whose_position_depends_on_the_parameters() -> None:
    # the bug: Abs(x) over (p, q) with q > p was left unevaluated, the kink
    # at 0 not placed against symbolic endpoints; the three cases by the
    # sign of the endpoints, the closed ones at 0 included
    p, q = symbols('p q')
    value = definite_integral(Abs(x), (x, p, q), q > p)
    # the three cases cover every pair of endpoints, so the unevaluated
    # branch may be dropped (Piecewise simplifies a condition given the
    # negation of the earlier ones); (the bug: the cases came back as a
    # Piecewise nested in the Piecewise on their disjunction, the
    # relations of the two written differently, then simplified)
    assert isinstance(value, Piecewise) and not any(pair.args[0].has(Piecewise) for pair in value.args)
    assert sum(1 for pair in value.args if not pair.args[0].has(Integral)) == 3
    assert value.subs({p: 1, q: 3}) == 4 and value.subs({p: -3, q: -1}) == 4
    assert value.subs({p: -1, q: 2}) == Rational(5, 2)
    assert value.subs({p: 0, q: 2}) == 2 and value.subs({p: -2, q: 0}) == 2
    branches = _cases_agree_with_quadrature(Abs(x), (x, p, q), q > p)
    assert len(branches) == 3
    # a condition the assumptions prove keeps the value alone
    assert definite_integral(Abs(x), (x, p, q), (p > 0) & (q > p)) == q**2 / 2 - p**2 / 2
    assert definite_integral(1 / sqrt(1 - x**2), (x, p, q), (p > -1) & (q > p) & (q < 1)) == -asin(p) + asin(q)


def test_points_not_known_real_are_not_cases_of_the_parameters() -> None:
    # the regression: the singularities +-I*y of x/(x**2 + y**2) for a plain
    # y, which SymPy leaves intersected with (p, q), were taken for points
    # whose position the assumptions do not settle, the budget went to the
    # cases of I*y against the endpoints and the methods never ran (Wester's
    # problem 48 came back unevaluated)
    p, q, y = symbols('p q y')
    value = definite_integral(x / (x**2 + y**2), (x, p, q), [p > 0, q > 0])
    assert not value.has(Integral)
    assert _same(value.subs({p: 1, q: 2, y: 3}), (log(13) - log(10)) / 2)


def test_cases_of_a_radical_singularity_are_possible_ones() -> None:
    # the bug (an audit against Mathematica 12.2): 1/(x**2 - c) over (0, 1)
    # with c > 0 came out with a branch under sqrt(c) < 0, a condition
    # which never holds, its value on the wrong branch of the logarithm
    # ((2*pi*I - log(3))/4 at c = 4): the SAT solver leaves relations of
    # sqrt(c) undecided, and the impossible case had no sample to be
    # checked at; the helper finds no sample for such a branch
    c = symbols('c')
    value = definite_integral(1 / (x**2 - c), (x, 0, 1), [c > 0])
    branches = _cases_agree_with_quadrature(1 / (x**2 - c), (x, 0, 1), [c > 0])
    condition = Or(*[condition for _, condition in branches])
    assert condition.subs(c, 4) is S.true and condition.subs(c, Rational(1, 4)) is S.false
    assert _same(value.subs(c, 4), -log(3) / 4)


def test_cases_of_singularities_listed_as_a_union() -> None:
    # the bug: 1/((x - a)*(x - b)) over (0, 1) with a < b was left
    # unevaluated: SymPy lists the singularities as a Union of the
    # intersections of {a} and {b} with the range, which was not read
    a_, b_ = symbols('a b')
    branches = _cases_agree_with_quadrature(1 / ((x - a_) * (x - b_)), (x, 0, 1), [a_ < b_], samples=5)
    condition = Or(*[condition for _, condition in branches])
    for finite in ((-2, -1), (2, 3), (-1, 2)):
        assert condition.subs({a_: finite[0], b_: finite[1]}) is S.true, finite
    for divergent in ((S.Half, 2), (-1, S.Half), (Rational(1, 4), Rational(3, 4))):
        assert condition.subs({a_: divergent[0], b_: divergent[1]}) is S.false, divergent


def test_cases_of_a_real_cube_root_singularity() -> None:
    # the bug: 1/(x**3 - c**3) over (0, 1) with c > 0 was left
    # unevaluated: SymPy writes the real singularity c as
    # Abs(c**3)**(1/3)*sign(c**3), whose position the solvers could not
    # decide, and the cases found no value
    c = symbols('c')
    branches = _cases_agree_with_quadrature(1 / (x**3 - c**3), (x, 0, 1), [c > 0], samples=5)
    condition = Or(*[condition for _, condition in branches])
    assert condition.subs(c, 2) is S.true and condition.subs(c, S.Half) is S.false


def test_cases_of_a_kink_without_an_antiderivative() -> None:
    # the bug: log(Abs(x - c)) over (0, 1) came back with the case c >= 1
    # only: the antiderivative, not found for the whole integrand, was
    # sought again on each piece of every case, and the cases c <= 0 and
    # 0 < c < 1 (where the integral converges) ran out of their time
    c = symbols('c')
    branches = _cases_agree_with_quadrature(log(Abs(x - c)), (x, 0, 1), samples=5)
    condition = Or(*[condition for _, condition in branches])
    for point in (-2, -S.Half, Rational(1, 3), S.Half, 2):
        assert condition.subs(c, point) is S.true, point


def test_exponentials_of_a_parameter_base_on_every_branch() -> None:
    # the bug: y**x over (0, 2) came out Piecewise((2*log(y), y <= 0),
    # ((y**2 - 1)/log(y), True)): differentiation under the integral sign
    # took SymPy's value of x*y**x over (0, 2), whose branch for y <= 0
    # is 2 (SymPy turns Ne(log(y), 0) into (y > 0) & Ne(y, 1)), and the
    # numerical check sampled y > 0 only; the principal value at y = -2
    # is 0.2009 - 0.9106*I, not 1.386 + 6.283*I, and 0 at y = -1, not 2*pi*I
    import mpmath
    from sympy_extras._numeric_sympy import reliable_value
    y = symbols('y')
    for f, lower, upper in ((y**x, 0, 2), (y**x, 0, 1), (y**x, 1, 3), (3 * y**x, 0, 2),
                            (y**(2 * x), 0, 2), (x * y**x, 0, 2), (y**x, -1, 2)):
        value = as_expr(definite_integral(f, (x, lower, upper)))
        # y = 1 is the removable singularity of (y**b - y**a)/log(y), left
        # generic as for (exp(k) - 1)/k
        for sample in (-2, -1, Rational(-1, 2), Rational(1, 2), 2, 3):
            if value.has(Integral):
                continue
            ours = reliable_value(value, 20, {y: S(sample)})
            assert ours is not None, (f, sample)
            g = lambdify(x, f.subs(y, sample), 'mpmath')
            expected = complex(mpmath.quad(g, [lower, upper]))
            assert abs(complex(ours) - expected) < 1e-10 * (1 + abs(expected)), (f, sample, ours, expected)
        if lower >= 0 and not value.has(Integral):
            # 0**x vanishes almost everywhere on the range
            assert value.xreplace({y: S.Zero}) == 0, f
    # (with the case y = 1 of its own, where the generic value is 0/0)
    assert definite_integral(y**x, (x, 0, 2)) == Piecewise((2, Eq(y, 1)), ((y**2 - 1) / log(y), True))


def test_every_branch_of_a_piecewise_value_is_verified() -> None:
    # the bug: a Piecewise value was checked at samples of the assumptions
    # only, all in its first branch, so that the wrong branch 2 of SymPy's
    # value of x*y**x over (0, 2) for y <= 0 passed
    y = symbols('y')
    wrong = Piecewise(((y**2 * (2 * log(y) - 1) + 1) / log(y)**2, (y > 0) & Ne(y, 1)), (2, True))
    right = Piecewise(((y**2 * (2 * log(y) - 1) + 1) / log(y)**2, Ne(y, 1)), (2, True))
    assert verify_numerically(wrong, x * y**x, x, S.Zero, S(2)) is False
    assert verify_numerically(right, x * y**x, x, S.Zero, S(2)) is True


def test_quadrature_on_a_segment_through_a_branch_point() -> None:
    # the bug: 2**log(z) and 3**log(z) from -I to I were left unevaluated:
    # the segment passes through the branch point 0 at its midpoint, a
    # node of the rules, and the quadrature was nan; the value (in the
    # principal branch, 2*I*cos(pi*log(c)/2)/(1 + log(c)) for c**log(z))
    # was accepted before only because nan compared as agreeing
    import mpmath
    z = symbols('z')
    for c in (2, 3):
        f = S(c)**log(z)
        segment = mpmath.quad(lambda u: mpmath.power(c, mpmath.log(-1j + 2j * u)) * 2j, [0, 0.5, 1])
        found = _quadrature(f, z, -I, I)
        assert found is not None and abs(found - complex(segment)) < 1e-12
        value = definite_integral(f, (z, -I, I))
        assert not value.has(Integral), value
        assert abs(complex(value.evalf(20)) - complex(segment)) < 1e-12, value


def test_quadrature_ignores_the_rounding_onto_an_endpoint_singularity() -> None:
    # the bug: sqrt(z)*acoth((1 - z)/(z + 1)) over (0, 1) (FriCAS's
    # mapleok in1947a) was left unevaluated: after z = u**2 the argument
    # of acoth rounds to 1 at the nodes next to u = 0, the integrand is oo
    # there, and the quadrature came out oo (accepted before only because
    # oo compared as agreeing); acoth((1 - z)/(1 + z)) is -log(z)/2 - I*pi/2
    # on (0, 1), so the value is 2/9 - I*pi/3
    import mpmath
    z, u = symbols('z u')
    found = _quadrature(u**2 * acoth((1 - u**2) / (u**2 + 1)), u, S.Zero, S.One)
    assert found is not None and abs(found - complex(Rational(1, 9) - I * pi / 6)) < 1e-12
    expected = mpmath.quad(lambda v: 2 * v**2 * (mpmath.log(2 / (1 - v**2)) - mpmath.log(-2 * v**2 / (1 - v**2))) / 2,
                           [0, 1])
    value = definite_integral(sqrt(z) * acoth((1 - z) / (z + 1)), (z, 0, 1))
    assert not value.has(Integral), value
    assert abs(complex(value.evalf(20)) - complex(expected)) < 1e-12, value
    # a value which is not finite away from the ends of the pieces still
    # makes the quadrature untrusted
    assert _quadrature(1 / (u - Rational(1, 3)) ** 2, u, S.Zero, S.One) is None


def test_halves_of_the_real_line_on_disjoint_regions() -> None:
    # the bug: the halves of exp(-(x - mu)**2) over (-oo, 0) and (0, oo)
    # hold for mu > 0 and for mu < 0 (|arg(mu)| < pi/2, |arg(-mu)| < pi/2);
    # their sum was returned under the conjunction, which holds nowhere,
    # and cancelled to 0 (REDUCE's defint 93, exp(-(x - mu)**2/(2*sigma**2))
    # over the real line, came out Piecewise((0, ...), (Integral, True))),
    # where the integral is sqrt(pi)
    mu = symbols('mu')
    found = native_definite._Integrator(None)._mapped(_core(exp(-(x - mu)**2)), _core_symbol(x), _core(-oo), _core(oo), 0)
    assert found is None or abs(complex(sympy_expr(found.value).subs(mu, 1).evalf(20)) - complex(sqrt(pi).evalf(20))) \
        < 1e-12, found


def test_nonelementary_binomial_differentials_before_the_range_is_mapped() -> None:
    from sympy import hyper
    from sympy_extras._numeric_sympy import reliable_value
    t = symbols('t')
    # the bug: the range was split at the factors of the radicands and
    # mapped to (0, 1) before the antiderivative route, which then saw
    # (2 - t)**(7/2)/sqrt(5*t**2 - 20*t + 16), no binomial differential,
    # and the value stayed unevaluated (antiderivative_integral has it);
    # the value is Mathematica's NIntegrate (20 digits)
    value = definite_integral(sqrt(t**7 / (1 - 5 * t**2)), (t, -1, Rational(-1, 2)))
    assert value.has(hyper), value
    number = reliable_value(value, 25)
    assert number is not None and abs(number - Rational('0.14558284510455127843538')) < 1e-18
    # across z = x**2 = 1, where the cases of the antiderivative meet (the
    # range is cut there); mpmath's quadrature on (0, 1, 2)
    value = definite_integral((t * (1 - t**2)**2)**Rational(1, 4), (t, 0, 2))
    number = reliable_value(value, 25)
    assert number is not None and abs(number - Rational('1.8068100787572723457302')) < 1e-18, value
    # the elliptic forms, cheap, keep their turn first
    value = definite_integral(sqrt(t - t**3), (t, 0, 1))
    assert not value.has(hyper, Integral), value
