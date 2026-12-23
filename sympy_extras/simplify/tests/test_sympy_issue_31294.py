"""The findings of sympy/sympy#31294 on the expansion of hypergeometric
functions, checked against mpmath."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Integer, Rational, Symbol, pi, sqrt
from sympy_extras.functions import floor
from sympy_extras.functions.special.hyper import Hyper, hyper
from sympy_extras.simplify.hyperexpand import hyperexpand


def test_parameters_outside_the_polynomial_domains() -> None:
    # C10: CoercionFailed ("the domain ... (EX) is not ported yet")
    for parameter, number in ((sqrt(2), mpmath.sqrt(2)), (pi, mpmath.pi)):
        value = hyperexpand(hyper([1, parameter], [parameter + 2], -1))
        assert not value.has(Hyper)
        assert abs(complex(value.evalf()) - complex(mpmath.hyp2f1(1, number, number + 2, -1))) < 1e-10
    z = Symbol('z', real=True)
    n = floor(z)
    closed = hyperexpand(hyper([1, n - 2], [n + 2], Integer(-1)))
    assert not closed.has(Hyper)
    for point in (Rational(61, 10), Rational(41, 5)):
        m = int(point.p//point.q)
        assert abs(complex(closed.subs(z, point).evalf()) - complex(mpmath.hyp2f1(1, m - 2, m + 2, -1))) < 1e-10
