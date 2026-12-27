"""Regression tests of the open bugs of group F on integrals."""
import time

from sympy_extras.core import I, Rational, Symbol, sqrt
from sympy_extras.settings import settings


def test_meijerint_indefinite_checks_off_the_unit_circle() -> None:
    # open bugs, group F, item 5: the check of the antiderivatives of x**(1/4)*log(x), log(x)/x**2,
    # x*log(x), sqrt(x)*log(x)**2 at x = I evaluated two G-functions with p = q on their circle of
    # convergence |x| = 1, at 1024 bits: 7 to 25 seconds each (the point is now 9*I/8)
    from sympy_extras.functions import log
    from sympy_extras.functions.special.hyper import meijerg
    from sympy_extras.integrals.meijerint import _off_the_circles, meijerint_indefinite
    x = Symbol('x')
    G = meijerg([], [1, 1, 2], [0, 0, 1], [], x)
    assert _off_the_circles(G, x, I, {}) == 9*I/8
    assert _off_the_circles(G, x, 1 + I, {}) == 1 + I
    # with p != q (a series which converges everywhere) the point stays
    assert _off_the_circles(meijerg([], [], [0], [], x), x, I, {}) == I
    for f in (x**Rational(1, 4)*log(x), log(x)/x**2, x*log(x), sqrt(x)*log(x)**2):
        start = time.perf_counter()
        assert meijerint_indefinite(f, x) is not None
        assert time.perf_counter() - start < 3*settings.time_scale
