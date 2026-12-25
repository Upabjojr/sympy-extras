"""Regression tests for the findings V83, V117-V134 of sympy/sympy#31275
in the integrals: the antiderivatives, the definite integrals and the
Laplace transforms whose expected values in SymPy's tests are wrong, each
checked here against mpmath's quadrature at sample values of the
parameters."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.concrete.summations import summation
from sympy_extras.core import Float, I, Integer, Rational, S, Symbol, oo, pi, sqrt
from sympy_extras.core.basic import Basic
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Chi, DiracDelta, Piecewise, Shi, besselj, cos, exp, log, sin
from sympy_extras.integrals.definite import _Integrator, definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral, is_unevaluated
from sympy_extras.integrals.laplace import transform
from sympy_extras.integrals.meijerint import meijerint_inversion
from sympy_extras.settings import configure

x, t = Symbol('x'), Symbol('t')
s, a, b = Symbol('s', positive=True), Symbol('a', positive=True), Symbol('b', positive=True)

#: the sample values of the parameters of the Laplace transforms
A0, B0, S0 = 0.7, 1.3, 3.1
VALUES: dict[Basic, Basic] = {a: Rational(7, 10), b: Rational(13, 10), s: Rational(31, 10)}


def _number(e: Expr, values: dict[Basic, Basic]) -> complex:
    value = numeric_value(e.subs(values), 120)
    assert value is not None, e
    return complex(value)


def _laplace(f: Callable[[mpmath.mpf], mpmath.mpf], at: float = S0) -> float:
    """``Integral(f(u)*exp(-at*u), (u, 0, oo))`` by quadrature."""
    return float(mpmath.quad(lambda u: f(u)*mpmath.exp(-at*u), [0, 1, 10, mpmath.inf]))


def _transform(f: Expr, as_integral: bool = True) -> complex:
    """The native Laplace transform of ``f`` at the sample values; with
    ``as_integral`` the definite integral has to give the same value."""
    value = transform(f, t, s)
    assert value is not None and not value.has(Integral), f
    if as_integral:
        assert definite_integral(f*exp(-s*t), (t, 0, oo)) == value
    return _number(value, VALUES)


def test_integrals_of_a_piecewise_with_a_periodic_condition() -> None:
    # sympy/sympy#31275 V83
    # SymPy: 1 for the first integral (the condition sin(x) >= 0 taken for [0, pi] only, so that
    # cos(x) is integrated over [2*pi, 5*pi/2]) and pi for the second
    f = Piecewise((-cos(x), sin(x) >= 0), (cos(x), True))
    assert definite_integral(f, (x, 2*pi, 5*pi/2)) == -1
    assert definite_integral(Piecewise((1, sin(x) >= 0), (0, True)), (x, 0, 4*pi)) == 2*pi
    # no antiderivative is claimed
    assert is_unevaluated(indefinite_integral(f, x))


def test_piecewise_rational_function_over_a_half_line() -> None:
    # sympy/sympy#31275 V117
    # the XFAIL test of SymPy expects 15235.9375*pi = 47865.1: the integral of c/(k*t + d)**2
    # from t0 is c/(k*(k*t0 + d)) = 20664.55
    t0 = Float('478.515625')*pi
    f = Piecewise((0, t - t0 < 0),
                  (Float('13.2075145209219')*pi/(Float('0.000871222')*t + Float('0.995'))**2, t - t0 >= 0))
    value = _number(definite_integral(f, (t, 0, oo)), {})
    c, k, d, start = 13.2075145209219*mpmath.pi, 0.000871222, 0.995, 478.515625*mpmath.pi
    assert abs(value - complex(c/(k*(k*start + d)))) < 1e-7
    assert abs(value - 20664.5535998409) < 1e-7


def test_reciprocal_of_one_plus_a_cosine_over_a_period() -> None:
    # sympy/sympy#31275 V118
    # the XFAIL test of SymPy expects 2*pi/sqrt(1 - a**2) for every positive a: the integral
    # diverges for a >= 1, where that value is imaginary. (Without the assumption a < 1 the value
    # comes as the case a < 1 of a Piecewise, the other case the unevaluated Integral: 7 s.)
    value = definite_integral(1/(1 + a*cos(x)), (x, 0, 2*pi), a < 1)
    assert value == 2*pi/sqrt(1 - a**2)
    expected = float(mpmath.quad(lambda u: 1/(1 + mpmath.cos(u)/2), [0, mpmath.pi, 2*mpmath.pi]))
    assert abs(_number(value, {a: Rational(1, 2)}) - expected) < 1e-12


def test_antiderivative_of_a_power_times_a_root_of_a_quadratic() -> None:
    # sympy/sympy#31275 V119
    # SymPy: a Piecewise whose branch with acosh(sqrt(5)*x/5) is selected for x < -sqrt(5) too,
    # where its derivative is not the integrand (F(-3) - F(-4) = 36.21*I for 33.83*I)
    antiderivative = indefinite_integral(x**2*sqrt(5 - x**2), x)
    assert not is_unevaluated(antiderivative)

    def integrand(u: mpmath.mpf) -> mpmath.mpc:
        return u**2*mpmath.sqrt(5 - u**2)

    for low, high in ((-4, -3), (3, 4), (-2, 1), (1, 2)):
        difference = _number(antiderivative, {x: Integer(high)}) - _number(antiderivative, {x: Integer(low)})
        assert abs(difference - complex(mpmath.quad(integrand, [low, high]))) < 1e-10, (low, high)


def test_square_of_a_cosine_over_its_argument_range() -> None:
    # sympy/sympy#31275 V120
    # SymPy's test expects, in the branch b = 0 of cos(pi*i*x/L)**2/(a + b*x) over (0, L), a
    # value with log(exp(-2*I*pi*i)), which is 0 at the integers i: the integral is L/(2*a) there
    i, length, c = Symbol('i'), Symbol('L'), Symbol('a')
    value = definite_integral(cos(pi*i*x/length)**2/c, (x, 0, length))
    for index in (Integer(1), Integer(2), Rational(3, 2), Rational(1, 4), Integer(0)):
        got = _number(value, {i: index, length: Integer(1), c: Integer(1)})
        w = float(index)
        expected = float(mpmath.quad(lambda u: mpmath.cos(mpmath.pi*w*u)**2, [0, 1]))
        assert abs(got - expected) < 1e-12, index
    assert _number(value, {i: Integer(3), length: Integer(4), c: Integer(5)}) == 0.4


def test_integral_of_a_sum_does_not_leak_the_index() -> None:
    # sympy/sympy#31275 V121
    # SymPy: a Piecewise with conditions on the index n of the sum, a free symbol of the result,
    # which is 0 at n = 0. Nothing is evaluated here: the index stays bound
    n, upper = Symbol('n'), Symbol('N')
    total = summation(sin(n*x), (n, 1, upper))
    assert total == Sum(sin(n*x), (n, 1, upper))
    twice = indefinite_integral(indefinite_integral(total, x), x)
    assert twice.free_symbols == {x, upper}
    assert twice.subs(n, 0) == twice


def test_antiderivative_of_a_root_of_a_quadratic_off_the_real_axis() -> None:
    # sympy/sympy#31275 V122
    # SymPy: Piecewise((acosh(x - I), Abs((x - I)**2) > 1), (-I*asin(x - I), True)), whose
    # derivative is minus the integrand for x < 0 (F(-1) - F(-2) has the sign of the integral
    # reversed). The integrand jumps at x = 0, where (x - I)**2 - 1 = -2 is on the cut of the root:
    # an antiderivative holds on each side of it
    antiderivative = indefinite_integral(1/sqrt((x - I)**2 - 1), x)
    assert not is_unevaluated(antiderivative)

    def integrand(u: mpmath.mpf) -> mpmath.mpc:
        return 1/mpmath.sqrt((u - 1j)**2 - 1)

    for low, high in ((Integer(-2), Integer(-1)), (Integer(-1), Rational(-1, 4)), (Rational(1, 4), Integer(1)),
                      (Integer(1), Integer(2))):
        difference = _number(antiderivative, {x: high}) - _number(antiderivative, {x: low})
        expected = complex(mpmath.quad(integrand, [float(low), float(high)]))
        assert abs(difference - expected) < 1e-10, (low, high)


def test_laplace_transform_of_a_reciprocal_of_a_shifted_variable() -> None:
    # sympy/sympy#31275 V123
    # SymPy: -b*exp(-a*s)*Ei(-a*s) (0.00575 at the sample values, for 0.441)
    value = _transform(b/(t + a))
    assert abs(value - _laplace(lambda u: B0/(u + A0))) < 1e-12
    assert abs(value - float(-B0*mpmath.exp(A0*S0)*mpmath.ei(-A0*S0))) < 1e-12


def test_laplace_transform_with_a_root_in_the_denominator() -> None:
    # sympy/sympy#31275 V124
    # SymPy: pi*sqrt(a)*exp(a*s)*erfc(sqrt(a)*sqrt(s)), wrong by the factor a
    value = _transform(1/(a*sqrt(t) + t**Rational(3, 2)))
    expected = float(mpmath.pi*mpmath.exp(A0*S0)*mpmath.erfc(mpmath.sqrt(A0*S0))/mpmath.sqrt(A0))
    assert abs(value - expected) < 1e-12
    # the integrand is 2/(a + v**2) in v = sqrt(u)
    quadrature = float(mpmath.quad(lambda v: 2*mpmath.exp(-S0*v**2)/(A0 + v**2), [0, 1, mpmath.inf]))
    assert abs(value - quadrature) < 1e-12


def test_laplace_transform_of_a_power_over_a_shifted_variable() -> None:
    # sympy/sympy#31275 V125
    # SymPy: 120*a**5*uppergamma(-5, a*s), without the factor exp(a*s) (0.0064 for 0.0560)
    # (4 s; the definite integral, which takes as long, gives the same expression)
    value = _transform(t**5/(t + a), as_integral=False)
    assert abs(value - _laplace(lambda u: u**5/(u + A0))) < 1e-12
    assert abs(value - float(120*A0**5*mpmath.exp(A0*S0)*mpmath.gammainc(-5, A0*S0))) < 1e-12


def test_laplace_transform_of_a_gaussian_times_the_variable() -> None:
    # sympy/sympy#31275 V126
    # SymPy: 1/(2*a) - s*erfc(s/(2*sqrt(a)))/(4*sqrt(pi)*a**(3/2)), without exp(s**2/(4*a)) and
    # with sqrt(pi) in the denominator (0.708 for 0.0761)
    value = _transform(t*exp(-a*t**2))
    assert abs(value - _laplace(lambda u: u*mpmath.exp(-A0*u**2))) < 1e-12
    root = mpmath.sqrt(A0)
    expected = 1/(2*A0) - mpmath.sqrt(mpmath.pi)*S0*mpmath.exp(S0**2/(4*A0))*mpmath.erfc(S0/(2*root))/(4*root**3)
    assert abs(value - float(expected)) < 1e-12


def test_laplace_transform_of_a_bessel_function_of_a_root() -> None:
    # sympy/sympy#31275 V128
    # SymPy: exp(b*(s - sqrt(a**2 + s**2)))/sqrt(a**2 + s**2), the exponent not halved (the table
    # has t**2 + 2*b*t under the root)
    value = _transform(besselj(0, a*sqrt(t**2 + b*t)))
    quadrature = float(mpmath.quadosc(
        lambda u: mpmath.besselj(0, A0*mpmath.sqrt(u**2 + B0*u))*mpmath.exp(-S0*u), [0, mpmath.inf], omega=A0))
    assert abs(value - quadrature) < 1e-10
    root = mpmath.sqrt(A0**2 + S0**2)
    assert abs(value - float(mpmath.exp(B0*(S0 - root)/2)/root)) < 1e-12


def test_laplace_transform_of_a_delta_function_of_a_quadratic() -> None:
    # sympy/sympy#31275 V129
    # SymPy: 1 - exp(-s). DiracDelta(t*(1 - t)) is DiracDelta(t) + DiracDelta(t - 1), a positive
    # measure: 1 + exp(-s) over a range with both zeros inside, and half of the first delta when
    # the range ends at 0 (the integral of DiracDelta(t) over (0, oo) is 1/2 here)
    f = DiracDelta(t*(1 - t))*exp(-s*t)
    assert definite_integral(f, (t, -1, 5)) == 1 + exp(-s)
    assert definite_integral(DiracDelta(t)*exp(-s*t), (t, 0, oo)) == Rational(1, 2)
    assert definite_integral(DiracDelta(t - 1)*exp(-s*t), (t, 0, oo)) == exp(-s)
    assert definite_integral(f, (t, 0, oo)) == Rational(1, 2) + exp(-s)
    assert transform(DiracDelta(t*(1 - t)), t, s) == Rational(1, 2) + exp(-s)


def _inverse_is_right(transformed: Expr, expected: Callable[[mpmath.mpf], mpmath.mpf],
                      image: Callable[[mpmath.mpf], mpmath.mpf]) -> bool:
    """Whether the native inverse Laplace transform of ``transformed`` (a
    function of ``s`` and ``a``, ``b``) is ``expected`` at sample points
    (or is not found), ``expected`` itself checked by its forward
    transform ``image`` at two points."""
    with mpmath.workdps(40):
        for point in (mpmath.mpf(7), mpmath.mpf(11)):
            forward = mpmath.quad(lambda u: expected(u)*mpmath.exp(-point*u), [0, 1, 4, mpmath.inf])
            if abs(forward - image(point)) > mpmath.mpf(10)**-20:
                return False
        found = meijerint_inversion(transformed, s, t)
        if found is None:
            return True
        for sample in (Rational(1, 5), Rational(1), Rational(5, 2)):
            got = numeric_value(found[0].subs({a: Rational(3, 2), b: Rational(5, 2), t: sample}), 160)
            if got is None or abs(got - expected(mpmath.mpf(sample.p)/sample.q)) > mpmath.mpf(10)**-25:
                return False
    return True


def test_inverse_laplace_transforms_with_roots_of_the_variable() -> None:
    a0, b0 = mpmath.mpf(3)/2, mpmath.mpf(5)/2
    root = mpmath.sqrt
    # sympy/sympy#31275 V130
    # SymPy: erfc in the term with sqrt(a)*sqrt(b), where erf is right
    assert meijerint_inversion((a - b)*sqrt(s)/(sqrt(s) + sqrt(a))/(s - b), s, t) is not None
    assert _inverse_is_right(
        (a - b)*sqrt(s)/(sqrt(s) + sqrt(a))/(s - b),
        lambda u: (root(a0*b0)*mpmath.exp(b0*u)*mpmath.erf(root(b0*u)) + a0*mpmath.exp(a0*u)*mpmath.erfc(root(a0*u))
                   - b0*mpmath.exp(b0*u)),
        lambda p: (a0 - b0)*root(p)/(root(p) + root(a0))/(p - b0))
    # sympy/sympy#31275 V131
    # SymPy: (-2*a*t + 1)*(erf(sqrt(a)*sqrt(t)) - 1)*exp(a*t) + 1 for the second term, whose
    # forward transform is a/s times the function
    assert _inverse_is_right(
        1/(sqrt(s) + sqrt(a))**2,
        lambda u: -2*root(a0*u)/root(mpmath.pi) + (2*a0*u + 1)*mpmath.exp(a0*u)*mpmath.erfc(root(a0*u)),
        lambda p: 1/(root(p) + root(a0))**2)
    # sympy/sympy#31275 V132
    # SymPy: -2*a**3*t**(5/2)*(2*a**2*t + 5)/(3*sqrt(pi)) for the first term
    assert _inverse_is_right(
        3/(sqrt(s) + a)**4,
        lambda u: 3*(-2*a0*u**mpmath.mpf('1.5')*(2*a0**2*u + 5)/(3*root(mpmath.pi))
                     + u*(4*a0**4*u**2 + 12*a0**2*u + 3)*mpmath.exp(a0**2*u)*mpmath.erfc(a0*root(u))/3),
        lambda p: 3/(root(p) + a0)**4)
    found = meijerint_inversion(1/(sqrt(s) + sqrt(a))**2, s, t)
    assert found is not None and meijerint_inversion(3/(sqrt(s) + a)**4, s, t) is not None


def test_laplace_integrals_by_the_theorems_before_the_slow_methods() -> None:
    # sympy/sympy#31275 V127, V133, V134
    # the Laplace integrals of log(t + a), Shi(t) and Chi(t) were right but
    # took 15 to 21 s: the antiderivatives and differentiation under the
    # integral sign spent the first half of the time limit before the
    # theorems on Meijer G-functions, the last of the methods, answered in
    # a second. The theorems are now tried before them
    integrator = _Integrator(None)
    found = integrator._laplace_theorems(log(t + a)*exp(-s*t), t, Integer(0), oo, 0)
    assert found is not None and found.condition == S.true
    # V127: (log(a) - exp(a*s)*Ei(-a*s))/s, not SymPy's (s*log(a) - exp(s/a)*Ei(-s/a))/s**2
    expected = float((mpmath.log(A0) - mpmath.exp(A0*S0)*mpmath.ei(-A0*S0))/S0)
    assert abs(_number(found.value, VALUES) - expected) < 1e-12
    assert abs(expected - _laplace(lambda u: mpmath.log(u + A0))) < 1e-10
    assert transform(log(t + a), t, s) == found.value
    # V133, V134: the values acoth(s)/s and -log(s**2 - 1)/(2*s), and the
    # abscissa of convergence 1 (Shi(t) and Chi(t) grow like exp(t)/(2*t)),
    # where SymPy's tests had -oo and s**2 > 1; the quadrature of the
    # numerical check is what is left of the time (4 s each): not here
    with configure(numerical_checks=False):
        shi = integrator._laplace_theorems(Shi(t)*exp(-s*t), t, Integer(0), oo, 0)
        chi = integrator._laplace_theorems(Chi(t)*exp(-s*t), t, Integer(0), oo, 0)
    assert shi is not None and chi is not None
    for at in (2, 3):
        point: dict[Basic, Basic] = {s: Integer(at)}
        assert abs(_number(shi.value, point) - float(mpmath.acoth(at)/at)) < 1e-12
        assert abs(_number(chi.value, point) + float(mpmath.log(at**2 - 1)/(2*at))) < 1e-12
    for found in (shi, chi):
        assert found.condition.subs(s, 2) == S.true and found.condition.subs(s, Rational(1, 2)) == S.false
    # not for a range which is not (0, oo), nor without an exponential
    assert integrator._laplace_theorems(log(t + a)*exp(-s*t), t, Integer(0), Integer(1), 0) is None
    assert integrator._laplace_theorems(1/(t**2 + a), t, Integer(0), oo, 0) is None
