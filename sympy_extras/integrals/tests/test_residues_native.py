"""Tests of the residue integrator on the objects of the core
(:mod:`sympy_extras.integrals.residues`): the values against hand
computations and mpmath's quadrature (independent sources), the helpers
(fractions with irrational coefficients, poles over ``ZZ_I``, the
synthetic division, the branch of the logarithm), and the agreement with
the SymPy face."""
from __future__ import annotations

from sympy_extras._timeout import clock
from typing import Callable, Optional

import mpmath

from sympy_extras._timeout import attempt
from sympy_extras.assumptions.ask import Assumptions, ask
from sympy_extras.core import I, Integer, Rational, S, Symbol, oo, pi, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import Eq, Gt, Lt, Ne
from sympy_extras.functions import abs_, cos, exp, log, sin, tan
from sympy_extras.integrals import residues
from sympy_extras.integrals.conditions import ConditionalValue
from sympy_extras.integrals.integral import is_unevaluated
from sympy_extras.integrals.residues import (fourier_integral, keyhole_integral, period_integral, poles,
                                             rational_function, real_line_integral, residue_integral)
from sympy_extras.settings import configure
from sympy_extras.simplify.simplify import simplify

x = Symbol('x')
a, b = Symbol('a', positive=True), Symbol('b', positive=True)
k, c = Symbol('k'), Symbol('c')


def _value(found: Optional[ConditionalValue]) -> Expr:
    assert found is not None
    return found.value


def _number(e: Expr) -> complex:
    return complex(e.evalf(30))


def _same(first: Expr, second: Expr) -> bool:
    if simplify(first - second) == 0:
        return True
    return abs(_number(first) - _number(second)) < 1e-20


def _quadrature(f: Callable[[mpmath.mpf], mpmath.mpf], lo: mpmath.mpf, hi: mpmath.mpf) -> complex:
    with mpmath.workdps(30):
        if lo == -mpmath.inf and hi == mpmath.inf:
            return complex(mpmath.quad(f, [-mpmath.inf, -1, 0, 1, mpmath.inf]))
        if hi == mpmath.inf:
            return complex(mpmath.quad(f, [lo, 1, mpmath.inf]))
        return complex(mpmath.quad(f, mpmath.linspace(lo, hi, 9)))


def test_rational_function_with_irrational_coefficients() -> None:
    # the constants are placeholders for the typed polynomials (no domain EX)
    fraction = rational_function((x + sqrt(2)) / ((x + sqrt(2)) * (x**2 + pi)), x)
    assert fraction is not None
    assert fraction.numerator.degree() == 0 and fraction.denominator.degree() == 2
    assert fraction.denominator.all_coeffs() == [S.One, S.Zero, pi]
    fraction = rational_function(1 / (x**2 + 2 * I * x - 1), x)
    assert fraction is not None and fraction.excess == 2
    assert rational_function(exp(x) / (x + 1), x) is None
    assert rational_function(S(3), x) is None


def test_poles_over_the_gaussian_integers() -> None:
    # the bug: with I a placeholder, the denominator (z**2 + 6*I*z - 1)**2 of
    # 1/(3 + sin(x))**2 in z = exp(I*x) was no square for the native roots,
    # whose quartic formula gave nothing; it is factored over ZZ_I first
    fraction = rational_function(1 / (x**2 + 6 * I * x - 1)**2, x)
    assert fraction is not None
    found = poles(fraction.denominator)
    assert found is not None
    assert sorted((str(p.point), p.multiplicity) for p in found) == \
        [('-3*I + 2*sqrt(2)*I', 2), ('-3*I - 2*sqrt(2)*I', 2)]
    # the multiplicities of a square with a parameter
    fraction = rational_function(1 / ((x**2 + 1)**2 * (x - a)), x)
    assert fraction is not None
    found = poles(fraction.denominator)
    assert found is not None
    assert sorted((str(p.point), p.multiplicity) for p in found) == [('-I', 2), ('I', 2), ('a', 1)]


def test_synthetic_division() -> None:
    q = residues._Polynomial([S.One, Integer(-2) * sqrt(2), Integer(2)], x)
    quotient = q.quotient_by_root(sqrt(2), 2)
    assert quotient.all_coeffs() == [S.One]
    q = residues._Polynomial([S.One, S.Zero, S.Zero, Integer(-1)], x)
    assert q.quotient_by_root(S.One, 1).all_coeffs() == [S.One, S.One, S.One]


def test_real_line() -> None:
    assert _same(_value(real_line_integral(1 / (x**4 + 1), x)), pi / sqrt(2))
    assert _same(_value(real_line_integral(x**2 / (x**4 + 1)**2, x)), pi * sqrt(2) / 8)
    assert _same(_value(real_line_integral(1 / (x**2 + 2 * x + 5)**2, x)), pi / 16)
    assert _same(_value(real_line_integral(1 / ((x**2 + a**2) * (x**2 + b**2)), x)), pi / (a * b * (a + b)))
    assert real_line_integral(x / (x**2 + 1), x) is None
    assert real_line_integral(1 / (x**2 - 1), x) is None
    assert real_line_integral(1 / (x**2 + c), x) is None
    # against mpmath
    value = _value(real_line_integral(1 / (x**6 + 1), x))
    assert abs(_number(value) - _quadrature(lambda t: 1 / (t**6 + 1), -mpmath.inf, mpmath.inf)) < 1e-20


def test_fourier() -> None:
    assert _same(_value(fourier_integral(cos(2 * x) / (x**2 + 1), x)), pi * exp(-2))
    assert _same(_value(fourier_integral(exp(-I * x) / (x**2 + 1), x)), pi * exp(-1))
    assert _same(_value(fourier_integral(cos(b * x) / (x**2 + a**2), x)), pi * exp(-a * b) / a)
    found = fourier_integral(x * sin(k * x) / (x**2 + 4), x)
    assert found is not None and found.condition == (k > 0)
    assert _same(found.value, pi * exp(-2 * k))
    assert _same(_value(fourier_integral(cos(x) / (x**2 + 1), x, half=True)), pi * exp(-1) / 2)
    assert fourier_integral(cos(x) / (x**2 + x + 1), x, half=True) is None
    assert fourier_integral(sin(x) / x, x) is None


def test_keyhole() -> None:
    assert _same(_value(keyhole_integral(sqrt(x) / (x**2 + 1), x)), pi / sqrt(2))
    found = keyhole_integral(x**c / (x + 1), x)
    assert found is not None and found.condition == ((c > -1) & (c < 0))
    assert _same(found.value, -pi / sin(pi * c))
    assert _same(_value(keyhole_integral(1 / ((x + 1) * (x + 2)), x)), log(2))
    assert _same(_value(keyhole_integral(log(x)**2 / (x**2 + 1), x)), pi**3 / 8)
    assert _same(_value(keyhole_integral(sqrt(x) / (x * (x + 1)), x)), pi)
    assert keyhole_integral(sqrt(x) / (x - 1), x) is None
    # a double pole with the branch of the logarithm: the derivation with
    # d L/dz = 1/z
    value = _value(keyhole_integral(x**Rational(1, 3) / (1 + x)**2, x))
    expected = _quadrature(lambda t: mpmath.cbrt(t) / (1 + t)**2, mpmath.mpf(0), mpmath.inf)
    assert abs(_number(value) - expected) < 1e-20


def test_period() -> None:
    assert _same(_value(period_integral(1 / (2 + cos(x)), x, 0, 2 * pi)), 2 * pi / sqrt(3))
    assert _same(_value(period_integral(1 / (3 + sin(x))**2, x, 0, 2 * pi)), 6 * pi / 8**Rational(3, 2))
    assert _same(_value(period_integral(cos(2 * x) / (5 - 4 * cos(x)), x, 0, 2 * pi)), pi / 6)
    assert _same(_value(period_integral(1 / (2 + tan(x)**2), x, 0, 2 * pi)), pi * (2 - sqrt(2)))
    found = period_integral(1 / (1 - 2 * a * cos(x) + a**2), x, 0, 2 * pi, a > 1)
    assert _same(_value(found), 2 * pi / (a**2 - 1))
    assert period_integral(1 / (1 + cos(x)), x, 0, 2 * pi) is None
    # placed at a sample, verified by the native quadratures
    found = period_integral(1 / (a + b * cos(x)), x, 0, 2 * pi, a > b)
    assert found is not None
    assert abs(_number(found.value.subs({a: 3, b: 1})) - float(2 * mpmath.pi / mpmath.sqrt(8))) < 1e-12
    with configure(numerical_checks=False):
        assert period_integral(1 / (a + b * cos(x)), x, 0, 2 * pi, a > b) is None


def _case_value(found: ConditionalValue, s: Symbol, value: Expr) -> Optional[Expr]:
    """The value of a result with cases at ``s = value``, ``None`` where no
    case holds."""
    cases = found.cases()
    pairs = cases if cases is not None else [(found.value, found.condition)]
    for branch, condition in pairs:
        holds = condition.subs(s, value)
        assert holds in (S.true, S.false), (condition, value)
        if holds == S.true:
            return branch.subs(s, value)
    return None


def _period_quadrature(f: Callable[[mpmath.mpf], mpmath.mpf]) -> complex:
    """``Integral(f, (x, 0, 2*pi))`` by mpmath."""
    return _quadrature(f, mpmath.mpf(0), 2 * mpmath.pi)


def test_period_cases_of_one_parameter() -> None:
    # 1/(c + cos(x)) without assumptions came back unevaluated: the real
    # line of c is cut at -1 and 1, where a pole crosses the unit circle,
    # and the cases with a value (|c| > 1) are written; for |c| < 1 a pole
    # lies on the circle and the integral diverges
    f = 1 / (c + cos(x))
    found = period_integral(f, x, 0, 2 * pi)
    assert found is not None
    for v in (Rational(3, 2), Integer(-2), Integer(5)):
        value = _case_value(found, c, v)
        w = mpmath.mpf(v.p) / v.q
        expected = _period_quadrature(lambda t: 1 / (w + mpmath.cos(t)))
        assert value is not None and abs(_number(value) - expected) < 1e-12
    for v in (Integer(-1), Integer(0), Rational(1, 2), Integer(1)):
        assert _case_value(found, c, v) is None
    # the Poisson kernel: the cases |k| < 1 (with k = 0, where the pole
    # 1/k goes to infinity, joined) and |k| > 1
    f = 1 / (1 - 2 * k * cos(x) + k**2)
    found = period_integral(f, x, 0, 2 * pi)
    assert found is not None
    for v in (Rational(1, 2), Rational(-1, 3), Integer(0), Integer(2), Integer(-3)):
        value = _case_value(found, k, v)
        w = mpmath.mpf(v.p) / v.q
        expected = _period_quadrature(lambda t: 1 / (1 - 2 * w * mpmath.cos(t) + w**2))
        assert value is not None and abs(_number(value) - expected) < 1e-12
    assert _case_value(found, k, Integer(1)) is None
    # a sine with complex coefficients in z, the value in its real form
    found = period_integral(1 / (1 + k * sin(x)), x, 0, 2 * pi, [k > 0, k < 1])
    assert found is not None and not found.value.has(I)
    assert _same(found.value, 2 * pi / sqrt(1 - k**2))


def test_poles_placed_at_a_sample_hold_on_one_side_of_the_crossings() -> None:
    # the bug: under c > 0, 1/(2 + c*cos(x)) was 2*pi/sqrt(4 - c**2) with
    # no condition, the poles placed at a sample below 2 and the value
    # checked at two more; for c > 2 a pole is on the unit circle and the
    # integral diverges
    found = period_integral(1 / (2 + c * cos(x)), x, 0, 2 * pi, c > 0)
    assert found is not None
    assert found.condition.subs(c, 3) == S.false
    assert found.condition.subs(c, 1) == S.true
    assert _same(found.value, 2 * pi / sqrt(4 - c**2))
    assert period_integral(1 / (2 + c * cos(x)), x, 0, 2 * pi, c > 3) is None


def test_period_cases_of_a_sign() -> None:
    # 1/(c + d*cos(x)) under c > Abs(d): the pole inside the unit circle is
    # -c/d + sqrt(c**2 - d**2)/d for d > 0 and the other one for d < 0, so
    # nothing was decided; the cases d > 0, d < 0 and d = 0 agree
    d = Symbol('d', real=True)
    found = period_integral(1 / (c + d * cos(x)), x, 0, 2 * pi, c > abs_(d))
    assert found is not None and found.condition == S.true
    assert _same(found.value, 2 * pi / sqrt(c**2 - d**2))
    # the case d = 0 of cos(x)/(c + d*cos(x)) is not the limit of the others
    found = period_integral(cos(x) / (c + d * cos(x)), x, 0, 2 * pi, c > abs_(d))
    assert found is not None
    zero = _case_value(found, d, Integer(0))
    assert zero == 0
    value = _case_value(found, d, Integer(-1))
    assert value is not None
    expected = _period_quadrature(lambda t: mpmath.cos(t) / (2 - mpmath.cos(t)))
    assert abs(_number(value.subs(c, 2)) - expected) < 1e-12


def test_dispatch() -> None:
    assert _same(_value(residue_integral(3 / (x**2 + 1), x, -oo, oo)), 3 * pi)
    assert _same(_value(residue_integral(1 / (x**2 + 1), x, 0, oo)), pi / 2)
    assert residue_integral(1 / (x**2 + 1), x, 0, 1) is None
    assert residue_integral(exp(-x), x, 0, oo) is None
    assert residue_integral(S.One, x, -oo, oo) is None


def test_numerical_poles_through_the_face() -> None:
    # the roots of x**4 + x**2 + x + 1 in radicals are unwieldy: CRootOf,
    # through the face (the only step of the module on SymPy)
    y = Symbol('y', real=True)
    value = _value(real_line_integral(1 / (y**4 + y**2 + y + 1), y))
    expected = _quadrature(lambda t: 1 / (t**4 + t**2 + t + 1), -mpmath.inf, mpmath.inf)
    assert abs(_number(value) - expected) < 1e-15


def test_poles_of_algebraic_coefficients_by_the_norm() -> None:
    # the bug: x/(x**4 + sqrt(2)*x + 3) over (-oo, oo) stayed unevaluated,
    # its roots in radicals being unwieldy and CRootOf taking rational
    # coefficients alone: the roots of the norm x**8 + 6*x**4 - 2*x**2 + 9
    # at which the quartic vanishes
    from sympy_extras.integrals.definite import definite_integral
    two = Integer(2)
    for f, g in ((x / (x**4 + sqrt(2) * x + 3), lambda t: t / (t**4 + mpmath.sqrt(2) * t + 3)),
                 (1 / (x**4 + sqrt(3) * x**3 + 1), lambda t: 1 / (t**4 + mpmath.sqrt(3) * t**3 + 1)),
                 (1 / ((x**2 + sqrt(2) * x + 3) * (x**4 + x + 1)),
                  lambda t: 1 / ((t**2 + mpmath.sqrt(2) * t + 3) * (t**4 + t + 1)))):
        value = definite_integral(f, (x, -oo, oo))
        expected = _quadrature(g, -mpmath.inf, mpmath.inf)
        assert abs(_number(value) - expected) < 1e-15, f
    fraction = rational_function(1 / (x**4 + sqrt(2) * x + 3), x)
    assert fraction is not None
    found = poles(fraction.denominator)
    assert found is not None and len(found) == 4 and all(pole.numeric for pole in found)
    # double roots: their multiplicities are the derivatives vanishing there
    fraction = rational_function(1 / (x**2 + sqrt(two) * x + 3)**2, x)
    assert fraction is not None
    double = residues._algebraic_poles(fraction.denominator)
    assert double is not None and sorted(pole.multiplicity for pole in double) == [2, 2]


def test_repeated_poles_of_algebraic_coefficients() -> None:
    # the bug: 1/((x**2 + sqrt(2)*x + 3)**2*(x**4 + sqrt(2)*x + 3)) over
    # (-oo, oo) stayed unevaluated, the norm route refusing multiple roots
    from sympy_extras.integrals.definite import definite_integral
    s2 = mpmath.sqrt(2)
    value = definite_integral(1 / ((x**2 + sqrt(2) * x + 3)**2 * (x**4 + sqrt(2) * x + 3)), (x, -oo, oo))
    assert not is_unevaluated(value)
    expected = _quadrature(lambda t: 1 / ((t**2 + s2 * t + 3)**2 * (t**4 + s2 * t + 3)), -mpmath.inf, mpmath.inf)
    assert abs(_number(value) - expected) < 1e-15
    # the multiplicities: the square of the quartic has four double roots
    fraction = rational_function(1 / (x**4 + sqrt(2) * x + 3)**2, x)
    assert fraction is not None
    found = residues._algebraic_poles(fraction.denominator)
    assert found is not None and [pole.multiplicity for pole in found] == [2, 2, 2, 2]


def test_numerically() -> None:
    # the relations unevaluated, as the questions about the poles come
    assert residues._numerically(Gt(sqrt(2), Rational(14, 10))) is True
    assert residues._numerically(Lt(sqrt(2), Rational(14, 10))) is False
    # an equality is refuted, never confirmed
    assert residues._numerically(Eq(sqrt(2), 1)) is False
    assert residues._numerically(Eq(sqrt(2)**2, 2)) is None


def test_an_enclosing_limit_is_not_a_slow_question() -> None:
    # the bug: the residue integrator asks the assumptions under a limit of
    # its own and took the expiry of an enclosing limit for its question
    # being slow, marking every later question slow and going on without
    # the answer; the expiry goes to the owner of the enclosing limit
    def slow(q: Boolean, assumptions: Assumptions) -> Optional[bool]:
        started = clock()
        while clock() - started < 5:
            pass
        return None

    locator = residues._Locator([k > 0])
    assert vars(residues)['ask'] is ask
    vars(residues)['ask'] = slow
    try:
        with configure(numerical_checks=False):
            assert attempt(lambda: (locator.decide(k + c > 0), 'went on'), 0.3) is None
    finally:
        vars(residues)['ask'] = ask
    assert not locator._slow


def test_the_face_agrees() -> None:
    import sympy
    from sympy_extras.integrals import residues_sympy
    from sympy_extras._numeric_sympy import core_expr
    X = sympy.Symbol('x')
    A = sympy.Symbol('a', positive=True)
    for f, lo, hi in [(1 / (X**4 + 1), -sympy.oo, sympy.oo), (sympy.cos(A * X) / (X**2 + 1), -sympy.oo, sympy.oo),
                      (sympy.sqrt(X) / (X**2 + 1), 0, sympy.oo), (1 / (2 + sympy.cos(X)), 0, 2 * sympy.pi)]:
        face = residues_sympy.residue_integral(f, X, lo, hi)
        native = residue_integral(core_expr(f), x, core_expr(lo), core_expr(hi))
        assert face is not None and native is not None
        assert core_expr(face.value) == native.value


def _mpmath_value(f: Expr, lo: Expr, hi: Expr, cuts: tuple[float, ...] = ()) -> complex:
    """The quadrature of the rational function ``f`` over ``(lo, hi)`` by
    mpmath at 30 digits, its coefficients evaluated once."""
    fraction = rational_function(f, x)
    assert fraction is not None
    with mpmath.workdps(30):
        top = [mpmath.mpc(_number(c)) for c in fraction.numerator.all_coeffs()]
        bottom = [mpmath.mpc(_number(c)) for c in fraction.denominator.all_coeffs()]
        points = [mpmath.mpf(_number(lo).real)] + [mpmath.mpf(c) for c in cuts] + [mpmath.mpf(_number(hi).real)]
        return complex(mpmath.quad(lambda t: mpmath.polyval(top, t) / mpmath.polyval(bottom, t), points))


def test_fourier_integrals_at_repeated_poles_through_definite() -> None:
    # the bug: exp(I*x)/(x**2 + 1)**2 over the real line stayed unevaluated
    # (pi/e): the halves of the line, tried before the residues, raised a
    # comparison of the non-real x + I in the singularities of the
    # antiderivative log(x + I), which took the residues down with them
    from sympy_extras.integrals.definite import definite_integral
    expected = {exp(I * x) / (x**2 + 1)**2: 1.1557273497909217,
                exp(-I * x) / (x**2 + 1)**2: 1.1557273497909217,
                x * exp(2 * I * x) / (x**2 + 4)**2: 0.02877013828932540j,
                (x + I) * exp(I * x) / (x**2 + 1)**3: 1.3001932685147920j,
                cos(2 * x) / ((x - 2 * I)**2 * (x + I)**2): 0.14302477279001100}
    for f, value in expected.items():
        started = clock()
        found = definite_integral(f, (x, -oo, oo))
        assert not is_unevaluated(found), f
        assert abs(_number(found) - value) < 1e-14, f
        assert clock() - started < 20, f


def test_finite_rational_integral_with_complex_coefficients() -> None:
    # the bug: rational functions with coefficients which are not all real
    # over finite ranges stayed unevaluated, after ~20 s: 1/(x - I) over (0, 1)
    # is log(2)/2 + I*pi/4; the values against mpmath's quadrature
    from sympy_extras.integrals.residues import finite_rational_integral
    one = Integer(1)
    assert _same(_value(finite_rational_integral(1 / (x - I), x, S.Zero, one)), log(2) / 2 + I * pi / 4)
    assert _same(_value(finite_rational_integral(1 / (x - I)**2, x, S.Zero, one)), (I - 1) / 2)
    cases = [(1 / (x**2 + I), S.Zero, one, ()), ((x + I) / (x**2 + x + 1 + I), S.Zero, one, ()),
             (1 / ((x - 2) * (x - I)), S.Zero, one, ()), (1 / ((x + 3)**2 * (x - I)), -one, one, ()),
             (x**3 / (x - I), S.Zero, Integer(2), ()), ((x**4 + I * x) / (x**2 + 1 + I), -one, one, ()),
             ((x - 2 * I) / (x - I)**3, S.Zero, one, ()), (1 / (x - I), one, S.Zero, ()),
             (1 / (x - I), Integer(-2), sqrt(2), ()), (1 / (x**2 - 2 * I * x - 2), Integer(-3), Integer(3), ()),
             (1 / (x - 1 - I / 1000), S.Zero, Integer(2), (1.0,)), (1 / (x**3 + I), Integer(-2), Integer(3), ()),
             # roots in CRootOf of the norm (Cardano's were thousands of operations)
             (1 / (x**3 + x + I), S.Zero, one, ()), (1 / (x**4 + 2 * I * x + 1), S.Zero, one, ())]
    for f, lo, hi, cuts in cases:
        found = finite_rational_integral(f, x, lo, hi)
        assert found is not None, f
        expected = _mpmath_value(f, lo, hi, cuts) if _number(lo).real < _number(hi).real \
            else -_mpmath_value(f, hi, lo, cuts)
        assert abs(_number(found.value) - expected) < 1e-15 * max(1.0, abs(expected)), f
    # a real pole on the range, real coefficients, parameters: not this method
    assert finite_rational_integral(1 / ((x - Rational(1, 2)) * (x - I)), x, S.Zero, one) is None
    assert finite_rational_integral(1 / (x**2 + 1), x, S.Zero, one) is None
    # (a real parameter, c, in a complex coefficient is one: see
    # test_complex_rational_functions_with_a_parameter)


def test_complex_rational_functions_over_finite_ranges_are_fast() -> None:
    # the bug: these spent ~20 s of the other methods before coming back
    # unevaluated, or (the first) with a value; where the poles cannot be
    # had, the answer is now quickly the unevaluated integral
    from sympy_extras.integrals.definite import definite_integral
    for f, value in [(1 / (x - I), 0.34657359027997264 + 0.7853981633974483j),
                     (1 / ((x - 2) * (x - I)), -0.25880867565647804 - 0.52210341952696311j),
                     (1 / (x**4 + 2 * I * x + 1), 0.56446336931858400 - 0.35554185841538800j)]:
        started = clock()
        found = definite_integral(f, (x, 0, 1))
        assert abs(_number(found) - value) < 1e-14, f
        assert clock() - started < 15, f
    for f in [1 / ((x - Rational(1, 2)) * (x - I))]:
        started = clock()
        assert is_unevaluated(definite_integral(f, (x, 0, 1)))
        assert clock() - started < 10, f
    # 1/(x**13 + x + I) was unevaluated too: the norm of degree 26 was refused
    # (at most 24); its roots are found within the budget now
    started = clock()
    found = definite_integral(1 / (x**13 + x + I), (x, 0, 1))
    assert clock() - started < 10, found
    assert abs(_number(found) - _quadrature(lambda t: 1 / (t**13 + t + 1j), mpmath.mpf(0), mpmath.mpf(1))) < 1e-12


def test_complex_rational_functions_with_poles_of_large_degree() -> None:
    # the bug: None (the integral unevaluated) whenever a pole was a CRootOf of
    # degree more than 8: those of the norms of degree 12 of x**6 + x + I and of
    # degree 20 of x**5 + sqrt(3)*x + I; radsimp, which took 10 s on their
    # coefficients, is not tried on them now
    from sympy_extras.integrals.residues import finite_rational_integral
    from sympy_extras.settings import settings
    cases: list[tuple[Expr, Callable[[mpmath.mpf], mpmath.mpc]]] = [
        (1 / (x**6 + x + I), lambda t: 1 / (t**6 + t + 1j)),
        (1 / (x**5 + sqrt(3) * x + I), lambda t: 1 / (t**5 + mpmath.sqrt(3) * t + 1j))]
    for f, numeric in cases:
        started = clock()
        found = _value(finite_rational_integral(f, x, Integer(0), Integer(1)))
        assert clock() - started < 5 * settings.time_scale, f
        assert abs(_number(found) - _quadrature(numeric, mpmath.mpf(0), mpmath.mpf(1))) < 1e-12, f


def test_complex_rational_functions_of_large_degree_as_root_sums() -> None:
    # the bug: 1/(x**16 + x + I) over (0, 1) took 10 s and 1/(x**20 + x + I) 29 s, isolating the complex
    # roots of the norms of degree 32 and 40 of the denominators; now the sum over the roots r of the
    # denominator, irreducible over QQ(I), of log((1 - r)/(0 - r))/Q'(r), a RootSum (Bronstein's full
    # partial fractions for repeated factors), against mpmath's quadrature
    from sympy_extras.integrals.residues import finite_rational_integral
    from sympy_extras.polys.rootoftools import RootSum
    from sympy_extras.settings import settings
    one = Integer(1)
    cases: list[tuple[Expr, Expr, Expr, tuple[float, ...]]] = [
        (1 / (x**16 + x + I), S.Zero, one, ()), (1 / (x**20 + x + I), S.Zero, one, ()),
        ((x**7 + 2 * I) / ((x**5 + x + I)**2 * (x - 3)), -one, Integer(2), (0.0, 1.0)),
        ((x**12 - I * x) / (x**9 + 3 * x + I), Rational(1, 2), Integer(-2), (-1.0, 0.0)),
        (1 / (x**3 + x + I), S.Zero, one, ())]
    for f, lo, hi, cuts in cases:
        started = clock()
        found = finite_rational_integral(f, x, lo, hi)
        assert clock() - started < 3 * settings.time_scale, f
        assert found is not None and found.value.has(RootSum), f
        expected = _mpmath_value(f, lo, hi, cuts) if _number(lo).real < _number(hi).real \
            else -_mpmath_value(f, hi, lo, cuts)
        assert abs(_number(found.value) - expected) < 1e-15 * max(1.0, abs(expected)), f
    # a real pole on the range, x = -1 (a root of the real and the imaginary parts of the denominator)
    assert finite_rational_integral(1 / ((x**3 + x + 2) * (x - I)), x, Integer(-2), one) is None


def _at(value: Expr, symbol: Symbol, v: Expr) -> Expr:
    """``value`` (a ``Piecewise`` of cases too) at ``symbol = v``."""
    replaced = value._xreplace_evaluated({symbol: v})
    assert isinstance(replaced, Expr)
    return replaced


def test_complex_rational_functions_with_a_parameter() -> None:
    # the bugs: 1/(x - 1/2 - c*I) over (0, 1) was -log(-2*I*c - 1) +
    # log(1 - 2*I*c) for every real c, I*pi at c = 0, where the pole 1/2 is on
    # the range and the integral diverges; 1/(x - a*I) for a > 0 spent 2.4 s
    # (6 s for a real c) in the methods for real coefficients, and
    # 1/((x - b)*(x - I)) for b > 0 came back unevaluated after 8 s. The
    # partial fractions hold wherever no pole is on the range: at every
    # value of the parameter except the isolated ones at which a pole is
    # real (the real roots of the resultant of the real and the imaginary
    # parts of the denominator) and those of a real factor x - b off it
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.residues import finite_rational_integral
    from sympy_extras.integrals.integral import Integral
    half, one = Rational(1, 2), Integer(1)
    found = finite_rational_integral(1 / (x - half - c * I), x, S.Zero, one)
    assert found is not None and found.condition == Ne(c, 0)
    started = clock()
    value = definite_integral(1 / (x - half - c * I), (x, 0, 1))
    assert clock() - started < 10
    assert _at(value, c, S.Zero).has(Integral)
    # a pole at an end at c = 0: the integral is oo there, a case of its own
    started = clock()
    value = definite_integral(1 / (x - c * I), (x, 0, 1))
    assert clock() - started < 10
    assert _at(value, c, S.Zero) == oo
    value = definite_integral(1 / (x**2 - x + Rational(1, 4) + c * I), (x, 0, 1))
    assert _at(value, c, S.Zero) == oo
    cases: list[tuple[Expr, Symbol, list[Expr]]] = [
        (1 / (x - half - c * I), c, [one, Integer(-2), Rational(1, 3)]),
        (1 / (x - c * I), c, [one, Integer(-3)]), (1 / (x - a * I), a, [one, Rational(1, 5)]),
        (1 / (x**2 - x + Rational(1, 4) + c * I), c, [one, Integer(-2)]),
        (x / (x**2 + I * c * x - Rational(3, 2)), c, [one, Integer(-3)]),
        (1 / ((x - b) * (x - I)), b, [Integer(2), Integer(5)])]
    for f, p, points in cases:
        started = clock()
        value = definite_integral(f, (x, 0, 1))
        assert clock() - started < 10, f
        for v in points:
            at = _at(value, p, v)
            assert not at.has(Integral), (f, v, value)
            expected = _mpmath_value(_at(f, p, v), S.Zero, one, (0.5,))
            assert abs(_number(at) - expected) < 1e-12 * max(1.0, abs(expected)), (f, v)
    # 0 < b < 1 puts the pole x = b inside the range: no value there
    assert _at(definite_integral(1 / ((x - b) * (x - I)), (x, 0, 1)), b, half).has(Integral)


def test_complex_rational_function_over_a_range_through_zero_is_fast() -> None:
    # the bug: 1/(x**2 + I) over (-2, 1/2) took 19 s (0.6 s over (0, 1)): the
    # radsimp of the logarithms of the partial fractions never returned
    # (test_radsimp_drops_a_radical_whose_terms_cancel)
    from sympy_extras.integrals.definite import definite_integral
    started = clock()
    value = definite_integral(1 / (x**2 + I), (x, -2, Rational(1, 2)))
    assert clock() - started < 8
    expected = _mpmath_value(1 / (x**2 + I), Integer(-2), Rational(1, 2), (0.0,))
    assert abs(_number(value) - expected) < 1e-14


def test_complex_rational_functions_sampled_off_their_moving_real_pole() -> None:
    # the bug: the numerical check of the value of x/((x - b)*(x - I)) over
    # (-1, 3) drew samples of b at which the real pole b is inside the range,
    # where the formula is not meant to hold, refuted it, and the integral
    # came back unevaluated after 9 s (19 s for (x - 3)/((x - r)*(x + 6 - I))
    # over (0, 1) with a real r); the samples are drawn where the pole is off
    # the range
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import Integral
    r = Symbol('r', real=True)
    cases: list[tuple[Expr, Symbol, Expr, Expr, list[Expr]]] = [
        (x / ((x - b) * (x - I)), b, Integer(-1), Integer(3), [Integer(4), Integer(7)]),
        ((x - 3) / ((x - r) * (x + 6 - I)), r, S.Zero, Integer(1), [Integer(2), Integer(-1), Rational(-1, 3)])]
    for f, p, lower, upper, points in cases:
        started = clock()
        value = definite_integral(f, (x, lower, upper))
        assert clock() - started < 8, f
        for v in points:
            at = _at(value, p, v)
            assert not at.has(Integral), (f, v, value)
            expected = _mpmath_value(_at(f, p, v), lower, upper, (0.5,))
            assert abs(_number(at) - expected) < 1e-12 * max(1.0, abs(expected)), (f, v)


def test_real_rational_functions_with_factors_of_degree_three_or_more() -> None:
    # the bug: 1/(x**5 + x + 1) and x/(x**9 + x + 1) over (0, 1) stayed unevaluated after 22 s (the
    # antiderivatives in Cardano's radicals with complex logarithms, or a RootSum whose check took 100 s);
    # now the sum over the roots of c(r)*log((1 - r)/(0 - r)) with the real forms of the factors of degree
    # two, checked against mpmath's quadrature at 30 digits
    from sympy_extras.integrals.definite import definite_integral
    from sympy_extras.integrals.integral import Integral
    from sympy_extras.integrals.residues import finite_rational_integral
    from sympy_extras.polys.rootoftools import RootSum
    one = Integer(1)
    cases = [(1 / (x**9 + x + 1), S.Zero, one), (1 / (x**5 + x + 1), S.Zero, one), (x / (x**9 + x + 1), S.Zero, one),
             (1 / (x**3 + x + 1), S.Zero, one), (x**6 / (x**5 + x + 1), S.Zero, Integer(2)),
             ((x**4 + 3) / ((x**3 - 2)**2 * (x**2 + 1) * (x - 3)), -one, one),
             (1 / (x**3 - 2), Integer(-3), Rational(1, 2)), (1 / ((x**2 - 2) * (x**3 + 3 * x + 7)), -one, one),
             (1 / (x**3 - 2), Rational(1, 2), Integer(-3))]
    for f, lo, hi in cases:
        found = finite_rational_integral(f, x, lo, hi)
        assert found is not None and found.value.has(RootSum), f
        expected = _mpmath_value(f, lo, hi) if lo < hi else -_mpmath_value(f, hi, lo)
        assert abs(_number(found.value) - expected) < 1e-20 * max(1.0, abs(expected)), f
    # a real pole on the range (2**(1/3)), or no factor of degree three: not this method
    assert finite_rational_integral(1 / (x**3 - 2), x, S.Zero, Integer(2)) is None
    assert finite_rational_integral(1 / ((x**2 + 1) * (x - 3)), x, S.Zero, one) is None
    start = clock()
    for f in (1 / (x**9 + x + 1), 1 / (x**5 + x + 1)):
        value = definite_integral(f, (x, S.Zero, one))
        assert not value.has(Integral)
        assert abs(_number(value) - _mpmath_value(f, S.Zero, one)) < 1e-20
    assert clock() - start < 30
