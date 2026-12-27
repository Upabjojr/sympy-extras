"""Regression tests of the open bugs of group G on integrals (older SymPy
bug reports which were left unevaluated)."""
from sympy_extras.core import Function, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.basic import Basic
from sympy_extras.core.expr import Expr
from sympy_extras.functions.elementary.trigonometric import Tan
from sympy_extras.functions import DiracDelta, cos, cosh, exp, sin, sinh, sqrt, tan
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral, is_unevaluated


def _number(e: Expr) -> complex:
    value = numeric_value(e, 100)
    assert value is not None, e
    return complex(value)


def _derivative_matches(F: Expr, f: Expr, x: Symbol, points: list[Expr]) -> bool:
    # a central difference of the values at 100 bits against the integrand
    import mpmath
    h = Rational(1, 10**10)
    for p in points:
        upper, lower, value = (numeric_value(e, 100) for e in (F.subs(x, p + h), F.subs(x, p - h), f.subs(x, p)))
        assert upper is not None and lower is not None and value is not None
        with mpmath.workprec(100):
            slope = (mpmath.mpc(upper) - mpmath.mpc(lower)) * 10**10 / 2
            if abs(slope - mpmath.mpc(value)) > 1e-12 * max(1, abs(mpmath.mpc(value))):
                return False
    return True


def test_squared_sech_and_csch_over_the_half_line_sympy_6875() -> None:
    # x**2/cosh(x)**2 over (0, oo) was left unevaluated after 50 s: the Mellin table had 1/cosh(x) and
    # 1/sinh(x) but not their squares (2**(2 - s)*gamma(s)*eta(s - 1) and 2**(2 - s)*gamma(s)*zeta(s - 1))
    x = Symbol('x')
    assert definite_integral(x**2/cosh(x)**2, (x, 0, oo)) == pi**2/12
    assert definite_integral(x**2/sinh(x)**2, (x, 0, oo)) == pi**2/6
    value = definite_integral(x**3/cosh(2*x)**2, (x, 0, oo))
    assert abs(_number(value) - 0.0845196260034089731921690894813) < 1e-14
    a = Symbol('a')
    found = definite_integral(x**a/cosh(x)**2, (x, 0, oo))
    # (mpmath's quadrature of x**(-1/2)/cosh(x)**2 over (0, oo))
    assert abs(_number(found.subs(a, Rational(-1, 2))) - 1.905562941221504003) < 1e-12


def test_gaussian_with_products_of_parameters_sympy_6524() -> None:
    # exp(-2*c*d*x*(1 - x) - 2*c*x) over (0, p) was left unevaluated: the coefficients of the quadratic are
    # products of the parameters; now the erfi form with the cases c*d = 0 (c = 0 and d = 0)
    import mpmath
    x, c, d, p = Symbol('x'), Symbol('c'), Symbol('d'), Symbol('p')
    value = definite_integral(exp(-2*c*d*x*(1 - x) - 2*c*x), (x, 0, p))
    assert not is_unevaluated(value)
    points: list[tuple[Expr | int, Expr | int, Expr | int]] = [
        (1, 1, 1), (-1, 2, Rational(1, 2)), (1 + I, Rational(-1, 2), 2), (0, 3, 1), (2, 0, 1), (1, -1, 1),
        (-2, -1, 1 + I), (0, 0, 3)]
    for cv, dv, pv in points:
        C, Dv, P = (_number(v) for v in (Integer(0) + cv, Integer(0) + dv, Integer(0) + pv))
        expected = complex(mpmath.quad(lambda t: mpmath.exp(-2*C*Dv*(P*t)*(1 - P*t) - 2*C*P*t)*P, [0, 1]))
        assert abs(_number(value.subs({c: cv, d: dv, p: pv})) - expected) < 1e-10


def test_triple_integral_of_a_delta_sympy_6427() -> None:
    # the triple integral of DiracDelta(x - y - z) over [0, 1] x [0, 1] x [0, oo) (the area of y <= x in the
    # unit square, 1/2) was Piecewise((1/2, (x <= 0) | (x > 1) | ((x > 0) & (x <= 1))), (Integral(...), True)):
    # the Heaviside(z - x) of the unevaluated inner integral in x was taken for a kink in z, with x a parameter
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    assert Integral(Integral(Integral(DiracDelta(x - y - z), y, 0, 1), x, 0, 1), z, 0, oo).doit() == Rational(1, 2)


def test_fundamental_theorem_for_undefined_functions_sympy_6407() -> None:
    # Integral(f(t).diff(t), (t, 0, x)) and the integral of f'(x - t) were left unevaluated
    t, x = Symbol('t'), Symbol('x')
    f = Function('f')
    assert Integral(f(t).diff(t), t, 0, x).doit() == f(x) - f(0)
    assert Integral(f(x).diff(x).subs(x, x - t), t, 0, x).doit() == f(x) - f(0)
    assert indefinite_integral(3*f(2*t).diff(t), t) == 3*f(2*t)
    # nothing is claimed for an integral which is no derivative
    assert is_unevaluated(Integral(t*f(t), t, 0, 1).doit())


def test_triple_integral_of_sin_xyz_sympy_5741() -> None:
    # the integral of sin(x*y*z) over [0, pi]**3 was unevaluated: the y-integral of a Piecewise in the
    # parameter z (the case Eq(y, 0) is of measure zero) and the last integral of
    # (EulerGamma + log(pi**2*z) - Ci(pi**2*z))/z, an entire function, were not done; now
    # pi**6*hyper((1, 1, 1), (3/2, 2, 2, 2), -pi**6/4)/8
    import mpmath
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    value = Integral(Integral(Integral(sin(x*y*z), x, 0, pi), y, 0, pi), z, 0, pi).doit()
    assert not is_unevaluated(value)
    mpmath.mp.dps = 20
    try:
        expected = complex(mpmath.quad(lambda v, w: (1 - mpmath.cos(mpmath.pi*v*w))/(v*w), [0, mpmath.pi],
                                       [0, mpmath.pi]))
    finally:
        mpmath.mp.dps = 15
    assert abs(_number(value) - expected) < 1e-12


def test_square_root_of_one_plus_sine_sympy_5677() -> None:
    # sqrt(2 + 2*sin(x)) was left unevaluated; the antiderivative is continuous on the real line (at
    # -pi/2 + 2*k*pi too, where 1 + sin(x) vanishes) and right at complex points
    x = Symbol('x')
    f = sqrt(2 + 2*sin(x))
    F = indefinite_integral(f, x)
    assert not is_unevaluated(F)
    points = [Integer(1), Integer(-1), Integer(3), Integer(-3), Integer(7), Integer(-10), Rational(1, 2) + I,
              -2 - 3*I/2, Integer(4) + I/3, Integer(-5) - I]
    assert _derivative_matches(F, f, x, points)
    e = Rational(1, 10**12)
    for p in (-pi/2, 3*pi/2, -5*pi/2):
        assert abs(_number(F.subs(x, p - e)) - _number(F.subs(x, p + e))) < 1e-9
        assert abs(_number(F.subs(x, p)) - _number(F.subs(x, p + e))) < 1e-9
    # (between two zeros of 1 + sin(x) the quadrature which checks a definite value is trusted)
    assert definite_integral(f, (x, -pi/2, pi)) == 4 + 2*sqrt(2)


def test_exponential_times_two_sinusoids_sympy_4232() -> None:
    # exp(x)*cos(a + b*x)*sin(c + d*x) was left unevaluated after two minutes (a quotient of tangent
    # polynomials from the other methods)
    x, a, b, c, d = (Symbol(s) for s in 'xabcd')
    f = exp(x)*cos(a + b*x)*sin(c + d*x)
    F = indefinite_integral(f, x)
    assert not is_unevaluated(F) and not F.has(Tan)
    cases: list[tuple[Expr | int, ...]] = [(1, 2, 3, 4), (Rational(1, 2), -1, 2, 1), (I, 2 + I, -1, Rational(1, 3)), (1, 3, 2, 3),
                                           (1, 3, 2, -3)]
    for values in cases:
        rule: dict[Basic, Basic] = {s: Integer(0) + v for s, v in zip((a, b, c, d), values)}
        assert _derivative_matches(F.subs(rule), f.subs(rule), x, [Integer(1), Rational(-3, 2), 2 + I])


def test_square_root_of_the_tangent_sympy_7051() -> None:
    # sqrt(tan(x)) was left unevaluated; right where tan(x) < 0 too (the logarithms apart, so that no cut is
    # crossed at tan(x) = -1) and at complex points
    x = Symbol('x')
    for f in (sqrt(tan(x)), tan(x)**Rational(1, 3), 1/sqrt(tan(2*x))):
        F = indefinite_integral(f, x)
        assert not is_unevaluated(F)
        assert _derivative_matches(F, f, x, [Rational(1, 3), Rational(-1, 2), Integer(2), Rational(1, 2) + I,
                                             -1 - I])
    F = indefinite_integral(sqrt(tan(x)), x)
    e = Rational(1, 10**12)
    assert abs(_number(F.subs(x, -pi/4 - e)) - _number(F.subs(x, -pi/4 + e))) < 1e-9


def test_cosine_and_hyperbolic_cosine_integrals_as_series() -> None:
    # the rewriting of the triple integral of sympy/sympy#5741 on its own: Cin(u) = EulerGamma + log(u) - Ci(u);
    # Integral(Cin(z)/z, (z, 0, T)) is Integral((1 - cos(u))/u*log(T/u), (u, 0, T))
    import mpmath
    from sympy_extras.core import EulerGamma
    from sympy_extras.functions import Chi, Ci, log
    z = Symbol('z')
    value = definite_integral((EulerGamma + log(z) - Ci(z))/z, (z, 0, 2))
    assert not is_unevaluated(value)
    assert abs(_number(value) - complex(mpmath.quad(lambda u: (1 - mpmath.cos(u))/u*mpmath.log(2/u), [0, 2]))) < 1e-12
    value = definite_integral((Chi(z) - EulerGamma - log(z))/z, (z, 0, 1))
    assert not is_unevaluated(value)
    assert abs(_number(value) - complex(mpmath.quad(lambda u: (mpmath.cosh(u) - 1)/u*mpmath.log(1/u), [0, 1]))) < 1e-12
