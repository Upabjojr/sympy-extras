"""Regression tests of missing answers of sympy/sympy#31275 and #30844."""
from __future__ import annotations

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import I, Integer, Rational, Symbol, diff, expand, pi, srepr
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import Heaviside, beta, cos, cosh, gamma, log, sin
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.indefinite import indefinite_integral
from sympy_extras.integrals.integral import Integral
from sympy_extras.integrals.mellin import mellin_transform
from sympy_extras.polys.domains import QQ
from sympy_extras.polys.polytools import Poly
from sympy_extras.polys.rings import PolyRing
from sympy_extras.printing.latex import latex
from sympy_extras.printing.pretty import pretty

x, n, N, p, q, r, a, b, s = (Symbol(name) for name in 'x n N p q r a b s'.split())


def test_trigonometric_over_linear() -> None:
    for f in (cos(2*x)/(3*x + 2), sin(x)/(x + 1), cos(pi*x)**2/(2 + 3*x), sin(x)*cos(3*x)/(2*x - 5), cosh(x)/(x + 4),
              cos(2*p*x)/(q + r*x)):
        F = indefinite_integral(f, x)
        assert not F.has(Integral), f
        at = {x: Rational(17, 5), p: Rational(2, 3), q: Rational(3, 2), r: Rational(4, 7)}
        value = numeric_value((diff(F, x) - f).subs(at), 80)
        assert value is not None and abs(value) < 1e-15, f
    value = numeric_value(definite_integral(cos(pi*x)**2/(2 + 3*x), (x, 0, 1)), 80)
    assert value is not None and abs(value - 0.158928237588204) < 1e-12


def test_finite_sum_term_by_term() -> None:
    F = indefinite_integral(Sum(sin(n*x), (n, 1, N)), x)
    assert F == Sum(-cos(n*x)/n, (n, 1, N))
    # (an index which may be 0 keeps the case)
    G = indefinite_integral(Sum(cos(n*x), (n, 0, N)), x)
    assert G.subs(N, 2).doit().subs(x, 1) == 1 + sin(Integer(1)) + sin(Integer(2))/2


def test_mellin_transform_of_pieces() -> None:
    f = (1 - x)**(b - 1)*Heaviside(1 - x) + a*(x - 1)**(b - 1)*Heaviside(x - 1)
    found = mellin_transform(f, x, s)
    assert found is not None
    at = {a: Rational(3, 7), b: Rational(1, 2), s: Rational(1, 4)}
    expected = beta(s, b) + a*gamma(1 - b - s)*gamma(b)/gamma(1 - s)
    value = numeric_value((found.transform - expected).subs(at), 80)
    assert value is not None and abs(value) < 1e-15
    assert mellin_transform(cos(x)*sin(x**2)**a + x, x, s) is None


def test_printed_polynomial_elements() -> None:
    f = Poly(x**2 - Rational(1, 2), x)
    g = PolyRing(QQ, ['x']).from_expr(f.as_expr())
    assert latex(g) == latex(f.as_expr()) and pretty(g) == pretty(f.as_expr())
    assert srepr(f) == "Poly(%s, Symbol('x'), domain='QQ')" % srepr(f.as_expr())


def test_segments_which_end_on_a_branch_cut() -> None:
    # sympy/sympy#31017 W5: log(z) tends to -I*pi at -1 from below
    z = Symbol('z')
    values = [(log(z)/z**2, -I, Integer(-1), 1 + pi/2 + I - I*pi),
              (log(z)/z**2, Integer(-1), -I, -1 - pi/2 - I + I*pi),
              (log(z)/z**2, I, Integer(-1), 1 + pi/2 - I + I*pi)]
    for f, start, end, expected in values:
        found = definite_integral(f, (z, start, end))
        assert not found.has(Integral), (f, start, end)
        assert expand(found - expected) == 0, (f, start, end, found)
