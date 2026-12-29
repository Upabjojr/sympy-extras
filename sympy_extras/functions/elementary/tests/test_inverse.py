"""The typed inverse trigonometric and hyperbolic functions against
SymPy's (the oracle): table values, special numbers, imaginary arguments,
compositions with the direct functions, derivatives, numerical values;
compared without letting SymPy re-evaluate the results."""
from __future__ import annotations

from typing import Callable

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import I, Integer, Rational, Symbol, oo, pi, zoo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.power import sqrt
from sympy_extras.functions import (Acos, Acosh, Asin, Atan, acos, acosh, acot, acoth, acsc, acsch, asec, asech, asin,
                                    asinh, atan, atanh, cos, cosh, cot, csc, sec, sin, sinh, tan, tanh)
from sympy_extras.functions.elementary import hyperbolic, trigonometric

x = Symbol('x')

INVERSES: list[tuple[Callable[[Expr], Expr], type[sympy.Function]]] = [
    (asin, sympy.asin), (acos, sympy.acos), (atan, sympy.atan), (acot, sympy.acot), (asec, sympy.asec),
    (acsc, sympy.acsc), (asinh, sympy.asinh), (acosh, sympy.acosh), (atanh, sympy.atanh), (acoth, sympy.acoth),
    (asech, sympy.asech), (acsch, sympy.acsch)]


def _arguments() -> list[Expr]:
    values: list[Expr] = [Integer(0), Integer(1), Integer(-1), Rational(1, 2), Rational(-1, 2), Integer(2), Integer(-3),
                          I, -I, 2*I, -3*I, oo, -oo, zoo, x, -x, I*x, -I*x, sqrt(Integer(2)), -sqrt(Integer(3))/2]
    tables = [trigonometric._asin_table(), trigonometric._atan_table(), trigonometric._acsc_table(),
              hyperbolic._acosh_table(), hyperbolic._acsch_table(), hyperbolic._asech_table()]
    for table in tables:
        for key in table:
            values.extend([key, -key])
    for a in [Integer(1), Integer(3), Integer(5), Integer(-2), Rational(7, 2), Integer(4), 3*pi/4, Rational(-9, 2)]:
        values.extend([sin(a), cos(a), tan(a), cot(a), sec(a), csc(a), sinh(a), tanh(a), -cos(a), -sec(a)])
    return values


def test_values_match_sympy() -> None:
    different: list[tuple[str, str, str, str]] = []
    for a in _arguments():
        sa = to_sympy(a)
        for f, g in INVERSES:
            if f is asec and str(a).startswith('-csc('):
                # SymPy's asec(-csc(t)) is pi/2 - acsc(csc(t)), the value of asec(csc(t)) (see
                # test_asec_of_a_negated_cosecant)
                continue
            if f in (acot, acoth) and a.is_zero is None:
                # SymPy takes the sign (and for acoth the factor I) out of an
                # argument which may be zero, where acot and acoth are not odd
                # (acot(-x) is -acot(x), -pi/2 at x = 0); kept as it is here
                # (functions/elementary/tests/test_known_bugs_33.py)
                continue
            ours, theirs = str(to_sympy(f(a), evaluate=False)), str(g(sa))
            if ours != theirs:
                different.append((f.__name__, str(a), ours, theirs))
    assert not different, different


def test_derivatives_and_numbers() -> None:
    sx = sympy.Symbol('x')
    for f, g in INVERSES:
        e = f(x**2 + 3)
        if f is asech:
            # x**2 + 3 may be on the cut x < -1 for a complex x, where SymPy's derivative has the other sign (see
            # test_derivative_of_asech_on_the_negative_axis): equal for a real x
            point: Expr
            for point in [Rational(1, 3), Integer(3)]:
                ours_d = complex(sympy_expr(to_sympy(e.diff(x).subs(x, point).evalf(30))))
                theirs_d = complex(sympy.N(g(sx**2 + 3).diff(sx).subs(sx, to_sympy(point)), 30))
                assert abs(ours_d - theirs_d) < 1e-25, point
        else:
            assert sympy.simplify(sympy_expr(to_sympy(e.diff(x))) - g(sx**2 + 3).diff(sx)) == 0, f
        for value in [Rational(1, 3), Integer(3), 2 + I]:
            ours = complex(sympy_expr(to_sympy(f(value).evalf(30))))
            theirs = complex(sympy.N(g(to_sympy(value)), 30))
            assert abs(ours - theirs) < 1e-25, (f, value)


def test_compositions_and_nodes() -> None:
    assert asin(sin(Integer(3))) == pi - 3 and acos(cos(Integer(4))) == -4 + 2*pi
    assert atan(tan(Integer(2))) == 2 - pi and asinh(sinh(Integer(2))) == 2 and atanh(tanh(Integer(1))) == 1
    assert asin(I*x) == I*asinh(x) and atan(I*x) == I*atanh(x) and acot(I*x) == -I*acoth(x)
    assert acos(Rational(1, 2)) == pi/3 and atan(sqrt(Integer(3))) == pi/3 and acosh(Rational(1, 2)) == I*pi/3
    # the classes never evaluate
    for cls, function, argument in [(Asin, asin, Integer(1)), (Acos, acos, Integer(0)), (Atan, atan, Integer(1)),
                                    (Acosh, acosh, Integer(1))]:
        node = cls(argument)
        assert node.args == (argument,) and function(argument) != node and node.doit() == function(argument)
    assert cosh(Integer(0)) == 1 and cot(pi/4) == 1 and csc(pi/2) == 1 and sec(Integer(0)) == 1


def test_asec_of_a_negated_cosecant() -> None:
    # audit of 2026-12-20: asec(-csc(t)) was pi/2 - acsc(csc(t)), the value of asec(csc(t)): asec(csc(-36*pi/17))
    # (-csc(2*pi/17)) was 13*pi/34 for 21*pi/34, asec(-csc(2)) 2 - pi/2 for 3*pi/2 - 2 (SymPy has the same)
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    assert asec(csc(-36*pi/17)) == 21*pi/34
    assert asec(-csc(Integer(2))) == 3*pi/2 - 2
    for t in (2*pi/17, Integer(2), Rational(9, 2), -pi/5, Rational(-1, 3)):
        for y in (csc(t), -csc(t)):
            found, value = numeric_value(asec(y), 100), numeric_value(y, 100)
            assert found is not None and value is not None
            with mpmath.workprec(100):
                assert abs(found - mpmath.acos(1/value)) < mpmath.mpf(10)**-25, (t, y)


def test_asin_at_the_branch_point_of_a_fractional_power() -> None:
    # the bug: the series of asin(a) at a -> 1 is that of asin(1 - t**2) in t = sqrt(1 - a), taken to
    # t**(2*n), enough when 1 - a is of order x**m with m >= 1 only: asin(1 - x**(1/3)).series(x, 0, 3)
    # stopped at the term of x**(5/6), with O(x**3) (SymPy has the same)
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.order import Order
    x = Symbol('x')
    for e in (asin(1 - x**Rational(1, 3)), acos(1 - x**Rational(1, 3)), asin(-1 + x**Rational(1, 2))):
        found = e.series(x, 0, 3)
        o = found.getO()
        assert isinstance(o, Order), found
        for k in (6, 9):
            point = Rational(1, 10**k)
            difference = numeric_value((e - found.removeO()).subs(x, point), 200)
            bound = numeric_value(o.expr.subs(x, point), 200)
            assert difference is not None and bound is not None
            assert abs(difference) < 10*abs(bound), (e, k, found)
