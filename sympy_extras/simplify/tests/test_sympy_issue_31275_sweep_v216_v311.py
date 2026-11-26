"""Regression tests for the findings V231 and V234 of sympy/sympy#31275
(tests of SymPy which cannot fail) on the native ``hyperexpand`` and
``exptrigsimp``: the comparisons which SymPy's tests meant to make."""
from __future__ import annotations

from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.functions import Abs, Piecewise, cos, cosh, log, meijerg, sin, sinh
from sympy_extras.simplify.hyperexpand import hyperexpand
from sympy_extras.simplify.trigsimp import exptrigsimp

x, z = Symbol('x'), Symbol('z')


def _confluent(m: Expr, inside: Expr, outside: Expr) -> None:
    """``hyperexpand(m)`` is ``inside`` for ``|z| < 1`` and ``outside`` for ``|z| > 1``, and the
    G-function itself (not its expansion) has these values at a point of each region."""
    assert hyperexpand(m) == Piecewise((inside, Abs(z) < 1), (outside, 1/Abs(z) < 1), (m, True))
    z0 = Rational(1, 5) + I/10
    assert abs(complex(m.subs(z, z0).evalf()) - complex(inside.subs(z, z0).evalf())) < 1e-10
    assert abs(complex(m.subs(z, 1/z0).evalf()) - complex(outside.subs(z, 1/z0).evalf())) < 1e-10


def test_meijerg_confluence_against_the_g_function() -> None:
    # sympy/sympy#31275 V231
    zero: Expr = Integer(0)
    _confluent(meijerg([], [1, 1], [0, 0], [], z), -log(z), zero)
    _confluent(meijerg([], [3, 1], [0, 0], [], z), -z**2/4 + z - log(z)/2 - Rational(3, 4), zero)
    _confluent(meijerg([1, 1], [], [], [0, 0], z), zero, -log(1/z))
    _confluent(meijerg([1, 1], [2, 2], [1, 1], [0, 0], z), -z*log(z) + 2*z, -log(1/z) + 2)
    _confluent(meijerg([Rational(1, 2)], [1, 1], [0, 0], [Rational(3, 2)], z), log(z)/2 - 1, zero)


def test_exptrigsimp_leaves_mixed_sums_alone() -> None:
    # sympy/sympy#31275 V234
    # every one of them, not the truth of a non-empty list
    for e in (cos(x) + sin(x), cos(x) - sin(x), cosh(x) + I*sinh(x), cosh(x) - I*sinh(x)):
        assert exptrigsimp(e) == e
