"""Division of polynomials in several variables (issue 75 of sympy-extras),
compared with SymPy's."""
from __future__ import annotations

import random

import pytest
import sympy

from sympy_extras.core import Rational, Symbol, expand
from sympy_extras.polys.polytools import Poly

x, y, a, b = (Symbol(s) for s in 'x y a b'.split())


def _compare(f: str, g: str) -> None:
    names = {'x': x, 'y': y, 'a': a, 'b': b, 'Rational': Rational}
    F, G = Poly(eval(f, names), x, y), Poly(eval(g, names), x, y)
    q, r = F.div(G)
    assert expand(q.as_expr()*G.as_expr() + r.as_expr() - F.as_expr()).cancel() == 0, (f, g)
    u, v = sympy.symbols('x y')
    sq, sr = sympy.Poly(sympy.sympify(f), u, v).div(sympy.Poly(sympy.sympify(g), u, v))
    assert sympy.cancel(sympy.sympify(str(q.as_expr())) - sq.as_expr()) == 0, (f, g)
    assert sympy.cancel(sympy.sympify(str(r.as_expr())) - sr.as_expr()) == 0, (f, g)
    assert q.domain == str(sq.domain) and r.domain == str(sr.domain), (f, g, q, sq)


def test_division_with_parameters() -> None:
    _compare('x**2*y + a*x*y + 1', 'x*y + a')
    _compare('a*x**2 + y', 'a*x + 1')
    _compare('x**2 + y', '2*x + a')
    _compare('x**2*y', 'a*x*y + x')
    _compare('x**3*y**2/a + b*x', 'x*y - a*b')


def test_division_over_numbers() -> None:
    _compare('x**2 + y**2', '2*x + y')
    _compare('x**2*y + x*y**2 + y**2', 'x*y - 1')
    rng = random.Random(7)
    for _ in range(25):
        f, g = (' + '.join('%d*x**%d*y**%d' % (rng.randint(-5, 5) or 1, rng.randint(0, 3), rng.randint(0, 3))
                           for _ in range(n)) for n in (5, 2))
        if Poly(eval(g, {'x': x, 'y': y}), x, y).is_zero:
            continue
        _compare(f, g)


def test_division_by_zero() -> None:
    with pytest.raises(ZeroDivisionError):
        Poly(x*y, x, y).div(Poly(0, x, y))
