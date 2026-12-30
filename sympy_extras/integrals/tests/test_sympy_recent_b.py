"""Regression tests of SymPy's recent issues on integration (opened since
2026-06, group B of the 2026-12 audit): each names the SymPy issue and
checks the value numerically, not its printed form."""
from __future__ import annotations

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import exp, sqrt
from sympy_extras.integrals.indefinite import indefinite_integral, is_antiderivative
from sympy_extras._numeric import reliable_value
from sympy_extras.core.evalf import numeric_value

x = Symbol('x')


def _vanishes(difference: Expr, values: dict[Symbol, Expr]) -> bool:
    residual = reliable_value(difference, 20, values)
    if residual is None:
        return False
    z = numeric_value(residual, 60)
    return z is not None and abs(complex(z)) < 1e-15


def test_sympy_30495_square_root_of_an_exponential() -> None:
    # the antiderivative of 1/(x*sqrt(exp(x))) for a complex x was
    # Ei(-x/2), whose derivative exp(-x/2)/x is -1/(x*sqrt(exp(x))) for
    # pi < im(x) < 3*pi (0.24 off at x = 1 + 5*I); since integration round 31
    # (Cherry's Ei method) the answer carries the locally constant factor
    # exp(x/2)/sqrt(exp(x)) = +-1, which makes it right for every complex x
    from sympy_extras.functions import Ei
    f = 1/(x*sqrt(exp(x)))
    assert is_antiderivative(Ei(-x/2), f, x) is False
    # (batch 35: Ei(-x/2) times sqrt(exp(x))/exp(x/2), which is 1 or -1 on
    # each strip of the plane)
    E = indefinite_integral(f, x)
    assert E == exp(x/2)*Ei(-x/2)/sqrt(exp(x))
    for z in (1 + 5*I, Rational(-3, 2) + 5*I, Rational(3, 4) - 7*I, Rational(1, 2) + I):
        assert _vanishes(E.diff(x) - f, {x: z})
    # right for a real x
    r = Symbol('r', real=True)
    g = 1/(r*sqrt(exp(r)))
    F = indefinite_integral(g, r)
    for point in (Rational(-3, 2), Rational(1, 3), Rational(7, 2)):
        assert _vanishes(F.diff(r) - g, {r: point})
    # the antiderivative of sqrt(exp(x)) is 2*sqrt(exp(x)) everywhere
    G = indefinite_integral(sqrt(exp(x)), x)
    complex_points: tuple[Expr, ...] = (Rational(1, 2) + 4*I, Rational(-3, 2) + 5*I, Rational(3, 4) - 7*I)
    for z in complex_points:
        assert _vanishes(G.diff(x) - sqrt(exp(x)), {x: z})
