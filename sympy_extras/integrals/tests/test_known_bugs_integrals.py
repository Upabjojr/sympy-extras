"""Regression tests of the known bugs of the integrals and of the partial
fractions (issues 75 and 77 of sympy-extras)."""
from __future__ import annotations

from sympy_extras.assumptions.facts import element
from sympy_extras.core import Basic, Expr, I, Integer, Rational, Symbol, diff, oo, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import atan, exp
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.risch.risch import risch_integrate
from sympy_extras.polys.partfrac import apart
from sympy_extras.sets import Reals

x, a, b, c = (Symbol(s) for s in 'x a b c'.split())


def _close(value: Expr, expected: Expr, at: dict[Basic, Basic]) -> bool:
    found = numeric_value(value.subs(at) - expected.subs(at), 80)
    return found is not None and bool(abs(found) < 1e-12)


def test_two_poles_which_coincide() -> None:
    value = definite_integral(1/((x - a)*(x - b)), (x, 0, 1))
    assert value.subs({a: 2, b: 2}) == Rational(1, 2)
    assert value.subs({a: -1, b: -1}) == Rational(1, 2)
    # (a double pole inside the range: no value)
    assert value.subs({a: Rational(1, 2), b: Rational(1, 2)}).has(Integral, oo)


def test_double_pole_in_the_range() -> None:
    real = element(a, Reals) & element(b, Reals)
    for value in (definite_integral(x**(-2), (x, a, b)), definite_integral(x**(-2), (x, a, b), real)):
        for (p, q), expected in {(-1, 1): oo, (1, -1): -oo, (0, 2): oo, (-2, 0): oo, (0, -2): -oo, (3, 3): Integer(0),
                                 (0, 0): Integer(0), (1, 2): Rational(1, 2), (-2, -1): Rational(1, 2),
                                 (2, 1): Rational(-1, 2)}.items():
            assert value.subs({a: p, b: q}) == expected, (p, q)
    assert definite_integral(x**(-2), (x, a, b), (a < 0) & (b > 0)) == oo
    value = definite_integral(-3/(2*x - c)**4, (x, 0, 1), element(c, Reals))
    assert value.subs(c, 1) == -oo and value.subs(c, 0) == -oo
    assert value.subs(c, 4) == definite_integral(-3/(2*x - 4)**4, (x, 0, 1))


def test_sign_of_a_divergence_over_a_reversed_range() -> None:
    real = element(b, Reals)
    for f, below in ((x**(-2), -oo), (exp(x)/x**2, -oo), (x**(-3), oo)):
        value = definite_integral(f, (x, 0, b), real)
        assert [value.subs(b, v) for v in (-2, 0, 3)] == [below, 0, oo], f
        assert definite_integral(f, (x, 0, b), b < 0) == below


def test_arctangent_of_a_reciprocal() -> None:
    value = definite_integral(atan(1/(x - c)), (x, 0, 1))
    # (the integral of atan(1/u) from -c to 1 - c, by an antiderivative on each side of 0)
    for v, expected in ((Rational(1, 3), 0.370029356932547), (Rational(4, 5), -0.669901918609485),
                        (Integer(2), -0.600042420541241)):
        found = numeric_value(value.subs(c, v), 80)
        assert found is not None and abs(found - expected) < 1e-12


def test_risch_with_powers_of_numbers() -> None:
    for f in (Integer(2)**x*exp(x), Integer(2)**x*exp(x)*exp(x/2 + 1), x*Integer(2)**x*Integer(3)**(2*x)):
        found = risch_integrate(f, x)
        assert not found.has(Integral)
        assert _close(diff(found, x), f, {x: Rational(2, 3)})


def test_apart_with_parameters_and_algebraic_numbers() -> None:
    at: dict[Basic, Basic] = {x: Rational(7, 3), a: Rational(2, 5), b: Rational(-3, 4)}
    for f in (1/((x**2 + a)*(x - I)), 1/((x**2 + a)*(x - sqrt(Integer(2)))), (x**4 + b)/((x + a)**2*(x - I)),
              (x + I*a)/((x**2 + a)*(x**3 + x + I)), 1/(a*x**2 + a*I*x)):
        found = apart(f, x)
        assert len(found.args) > 1 and _close(found, f, at), f
    for f in (1/((x**2 + a)*(x - I)), 1/((x**2 + a)*(x - sqrt(Integer(2)))), (x + I*a)/((x**2 + a)*(x - I))):
        found = apart(f, x, full=True)
        for v in (Rational(7, 3), Rational(-1, 2)):
            assert _close(found, f, {**at, x: v}), f
