"""The typed Si, Ci, Shi, Chi, li and Li against SymPy (the oracle),
compared without letting SymPy re-evaluate the results."""
from __future__ import annotations

from typing import Callable

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, nan
from sympy_extras.functions import Chi, Ci, Li, Shi, Si, li

x = Symbol('x')
p = Symbol('p', positive=True)

FUNCTIONS: list[tuple[Callable[[Expr], Expr], Callable[[sympy.Expr], sympy.Expr]]] = [
    (Si, sympy.Si), (Ci, sympy.Ci), (Shi, sympy.Shi), (Chi, sympy.Chi), (li, sympy.li), (Li, sympy.Li)]


def values() -> list[Expr]:
    return [Integer(0), Integer(1), Integer(2), Integer(-1), Rational(1, 2), Float('0.5'), oo, -oo, nan, I, -I, x, -x,
            I*x, -I*x, 2*I*x, p, -p, x + 1, -x - 1]


def sympy_value(e: Expr) -> sympy.Expr:
    return sympy_expr(to_sympy(e))


def test_values_match_sympy() -> None:
    different = []
    for a in values():
        sa = sympy_value(a)
        for ours_f, theirs_f in FUNCTIONS:
            ours, theirs = str(to_sympy(ours_f(a), evaluate=False)), str(theirs_f(sa))
            if ours != theirs and theirs != 'Li(1)':  # (no value in SymPy: test_values_at_singular_points)
                different.append((ours_f.__name__, str(a), ours, theirs))
    assert not different, different


def test_derivatives_and_numbers() -> None:
    sx = sympy.Symbol('x')
    for f, g in FUNCTIONS:
        assert str(to_sympy(f(x**2).diff(x), evaluate=False)) == str(g(sx**2).diff(sx)), f
        for value in [Rational(1, 3), Integer(3), 2 + I]:
            ours = complex(sympy_value(f(x).subs(x, value).evalf(20)))
            assert abs(ours - complex(sympy.N(g(sympy_value(value)), 20))) < 1e-13, (f, value)


def test_li_at_one_has_enough_terms() -> None:
    # the bug: li(z) at z -> 1 is EulerGamma + log(log(z)) + sum(log(z)**k/(k*k!)), and the sum was
    # cut after n terms whatever the order of log(z): li(1 + x**(2/3)).series(x, 0, 3) had the term
    # -x**2/24 of log(z)**2 and lacked x**2/18 of log(z)**3 (SymPy has the same)
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import EulerGamma
    from sympy_extras.core.order import Order, order
    from sympy_extras.functions import log, sqrt
    assert li(1 + x).series(x, 0, 3) == EulerGamma + log(x) + x/2 - x**2/24 + order(x**3, x)
    found = li(1 + x**Rational(2, 3)).series(x, 0, 3)
    assert found.coeff(x, 2) == Rational(1, 72), found
    for e in (li(1 + x**Rational(2, 3)), li(1 + sqrt(x)), li(1 + x**Rational(1, 3) + x)):
        for n in (2, 3, 4):
            found = e.series(x, 0, n)
            o = found.getO()
            assert isinstance(o, Order), found
            for k in (6, 9, 12):
                point = Rational(1, 10**k)
                difference = numeric_value((e - found.removeO()).subs(x, point), 300)
                bound = numeric_value(o.expr.subs(x, point), 300)
                assert difference is not None and bound is not None
                assert abs(difference) < 10*abs(bound), (e, n, k, found)


def test_li_below_one_is_real() -> None:
    # the bug: li(z) = Ei(log(z)) is real on (0, 1), and its series at z -> 1 from below had the I*pi of
    # log(log(z)) for log(z) < 0: li(1 - x).series(x, 0, 3) was I*pi + EulerGamma + log(x) - x/2 - x**2/24,
    # li(1 + x*log(x)) had log(log(x)) (SymPy has the first)
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import EulerGamma
    from sympy_extras.core.order import order
    from sympy_extras.functions import log
    assert li(1 - x).series(x, 0, 3) == EulerGamma + log(x) - x/2 - x**2/24 + order(x**3, x)
    assert li(1 + x).series(x, 0, 3, '-') == EulerGamma + log(-x) + x/2 - x**2/24 + order(x**3, x)
    for e, point, direction in ((li(1 - x**2), Rational(1, 10**6), '+'), (li(1 + x*log(x)), Rational(1, 10**8), '+'),
                                (li(1 + x), Rational(-1, 10**6), '-')):
        found = e.series(x, 0, 3, direction).removeO()
        value = numeric_value((e - found).subs(x, point), 200)
        assert value is not None and abs(value) < 1e-10, (e, found)
