"""The typed floor, ceiling and frac against SymPy (the oracle), compared
without letting SymPy re-evaluate the results."""
from __future__ import annotations

from typing import Callable

import sympy

from sympy_extras._typing_sympy import as_expr as sympy_expr
from sympy_extras.core import E, I, Integer, Rational, Symbol, oo, pi, zoo
from sympy_extras.interop import to_sympy
from sympy_extras.core.expr import Expr
from sympy_extras.core.numbers import Float, nan
from sympy_extras.core.power import sqrt
from sympy_extras.functions import Ceiling, Floor, Frac, ceiling, exp, floor, frac, log, sin

x, y = Symbol('x'), Symbol('y')
r = Symbol('r', real=True)
n = Symbol('n', integer=True)
p = Symbol('p', positive=True)

FUNCTIONS: list[tuple[Callable[[Expr], Expr], Callable[[sympy.Expr], sympy.Expr]]] = [
    (floor, sympy.floor), (ceiling, sympy.ceiling), (frac, sympy.frac)]


def arguments() -> list[Expr]:
    values: list[Expr] = [Integer(0), Integer(3), Integer(-2), Rational(7, 2), Rational(-7, 2), Rational(1, 3),
                          Float('2.5'), Float('-0.25'), pi, -pi, E, -E, sqrt(Integer(2)), -sqrt(Integer(3)),
                          pi/4, -pi/4, 2*pi, I, 2*I, Rational(5, 2)*I, -pi*I, 3 + 2*I, Rational(1, 2) + I*pi,
                          nan, zoo, oo, -oo, x, -x, r, n, 2*n, n + Rational(5, 2), x + 3, x - Rational(1, 2),
                          x + pi, r + I, I*r, I*x, x + y, floor(x), -floor(x), ceiling(x) + 1, p, -p, p/(p + 1),
                          1/(p + 1), -1/(p + 1), exp(Integer(2)), log(Integer(10)), sin(Integer(1)),
                          n + pi + I*Rational(3, 2), sqrt(Integer(2)) + I*x]
    return values


def test_values_match_sympy() -> None:
    different: list[tuple[str, str, str, str]] = []
    for a in arguments():
        sa = sympy_expr(to_sympy(a))
        for ours_f, theirs_f in FUNCTIONS:
            ours, theirs = str(to_sympy(ours_f(a), evaluate=False)), str(theirs_f(sa))
            if ours != theirs:
                different.append((ours_f.__name__, str(a), ours, theirs))
    assert not different, different


def test_facts_agree_with_sympy() -> None:
    names = ['real', 'integer', 'finite', 'negative', 'nonnegative', 'positive', 'nonpositive', 'zero', 'imaginary']
    for a in arguments():
        if a in (oo, -oo):
            continue  # frac(oo) is AccumBounds(0, 1) in SymPy
        for f, _ in FUNCTIONS:
            node = f(a)
            s = sympy_expr(to_sympy(node))
            for name in names:
                got = node._ask(name)
                if got is not None:
                    assert got == getattr(s, 'is_' + name), (node, name, got)


def test_numbers_and_nodes() -> None:
    for f, g in FUNCTIONS:
        for value in [Rational(7, 3), -pi, 2 + Rational(5, 2)*I]:
            ours = complex(sympy_expr(to_sympy(f(x).subs(x, value).evalf(20))))
            theirs = complex(sympy.N(g(sympy_expr(to_sympy(value))), 20))
            assert abs(ours - theirs) < 1e-15, (f, value)
    for cls, function in [(Floor, floor), (Ceiling, ceiling), (Frac, frac)]:
        node = cls(Rational(7, 2))
        assert type(node) is cls and function(Rational(7, 2)) != node and node.doit() == function(Rational(7, 2))


def test_evalf_of_a_floor_next_to_an_integer() -> None:
    # sympy/sympy#31275, V57: log(8)/log(2) is 3, the argument is
    # 3 - exp(-1000) and its floor 2; SymPy's evalf answers 3.0
    from sympy_extras.core import Float
    below = log(8)/log(2) - exp(-1000)
    above = log(8)/log(2) + exp(-1000)
    assert Floor(below).evalf() == Float(2) and Ceiling(below).evalf() == Float(3)
    assert Floor(above).evalf() == Float(3) and Ceiling(above).evalf() == Float(4)
    assert Floor(-above).evalf() == Float(-4) and Ceiling(-below).evalf() == Float(-2)
    assert Floor(sqrt(2)**2 + pi - pi).evalf() == Float(2)
    assert Floor(pi).evalf() == Float(3) and Ceiling(pi + I*E).evalf() == Float(4) + Float(3)*I
    assert Floor(Rational(7, 2)).evalf() == Float(3) and Floor(Float(3)).evalf() == Float(3)


def test_fractional_part_of_a_sum_with_an_imaginary_number() -> None:
    # frac(z + I/2) was frac(z) + I/2, with the imaginary part 5/4 at z = 1/3 + 3*I/4 (SymPy too)
    from sympy_extras.functions import frac
    z, real = Symbol('z'), Symbol('r', real=True)
    at = Rational(1, 3) + 3*I/4
    for e in (z + I/2, 2*z - I/3, z + 5*I/2, z*(1 + I) + I/2 + Rational(1, 2)):
        assert frac(e).subs(z, at) == frac(e.subs(z, at)), e
    assert frac(z + 2*I) == frac(z)
    assert frac(real + I/2) == frac(real) + I/2


def test_facts_of_the_integer_parts_of_numbers_which_are_not_real() -> None:
    # floor(y).is_zero was False for an imaginary y, and floor(I/2) is 0; frac(1/2 + 3*I) is real, frac(3*I) is 0
    from sympy_extras.functions import Ceiling, Floor, Frac
    y, w = Symbol('y', imaginary=True), Symbol('w', complex=True, extended_real=False)
    for s, values in ((y, [I/2, -I/2, 3*I]), (w, [Rational(-1, 2) + I/2, Rational(1, 2) - I/2, 2 + 3*I, 2 + I/2])):
        for f in (Floor, Ceiling, Frac):
            node = f(s)
            known = [node.is_real, node.is_integer, node.is_zero, node.is_negative, node.is_positive, node.is_nonnegative,
                     node.is_nonpositive, node.is_imaginary]
            for value in values:
                v = f.apply(value)
                true = [v.is_real, v.is_integer, v.is_zero, v.is_negative, v.is_positive, v.is_nonnegative, v.is_nonpositive,
                        v.is_imaginary]
                assert all(a is None or a == b for a, b in zip(known, true)), (node, value)
