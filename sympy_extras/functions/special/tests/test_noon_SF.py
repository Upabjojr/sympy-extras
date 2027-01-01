"""Noon round, task SF: the zeta functions and the hypergeometric functions
at special points, checked against mpmath at 45 digits."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import I, Integer, Rational, Symbol, expand_func, pi, zoo
from sympy_extras.core.numbers import Catalan, NaN
from sympy_extras.core._precision import working_precision
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.power import sqrt
from sympy_extras.functions import lerchphi, polylog, zeta
from sympy_extras.functions.special.zeta_functions import LerchPhi, PolyLog, Zeta

BITS = 400


def _agrees(e: Expr, reference: Callable[[], mpmath.mpc], digits: int = 45) -> bool:
    """Whether the value of ``e`` is ``reference()`` to ``digits`` digits."""
    with working_precision(BITS):
        value = numeric_value(e, BITS)
        exact = mpmath.mpc(reference())
        return value is not None and abs(value - exact) <= mpmath.mpf(10)**(-digits)*max(1, abs(exact))


def _number(e: Expr) -> mpmath.mpc:
    value = numeric_value(e, BITS)
    assert value is not None
    return value


def test_polylog_at_one_where_the_series_diverges() -> None:
    # polylog(s, 1) was zeta(s) for every s, as in SymPy and mpmath: polylog(0, 1) was -1/2 and polylog(-1, 1)
    # -1/12, but polylog(0, z) = z/(1 - z) and polylog(-1, z) = z/(1 - z)**2 have a pole at 1; polylog(1/2, 1) was
    # zeta(1/2) = -1.46, where the series of positive terms diverges and the function grows like
    # sqrt(pi)/sqrt(1 - z)
    p = Symbol('p', positive=True)
    q = Symbol('q', nonnegative=True)
    for s in (Integer(0), Integer(-1), Integer(-4), Rational(1, 2), Rational(-7, 3), Rational(1, 2) + I, -p, 1 - q):
        assert polylog(s, 1) == zoo, s
    # on the line re(s) = 1 the function is bounded next to 1 and has no limit there
    assert isinstance(polylog(1 + I, 1), NaN)
    # where the series converges, and for a symbolic order (the generic value, SymPy's)
    s = Symbol('s')
    assert polylog(2, 1) == pi**2/6 and polylog(Rational(3, 2), 1) == zeta(Rational(3, 2))
    assert polylog(1 + p, 1) == zeta(1 + p) and polylog(s, 1) == zeta(s)
    # the nodes at 1 had mpmath's value zeta(s), now none
    for s in (Rational(1, 2), Integer(0), 1 + I):
        assert numeric_value(PolyLog(s, Integer(1)), 53) is None
        assert numeric_value(LerchPhi(Integer(1), s, Rational(1, 3)), 53) is None
    assert _agrees(PolyLog(Rational(3, 2), Integer(1)), lambda: mpmath.zeta(1.5))
    # expand_func(lerchphi(1, 1/2, 1/3)) was zeta(1/2, 1/3)
    assert expand_func(lerchphi(1, Rational(1, 2), Rational(1, 3))) == zoo
    assert expand_func(lerchphi(1, 2, Rational(1, 3))) == zeta(2, Rational(1, 3))


def test_hurwitz_zeta_at_rationals_of_small_denominators() -> None:
    # zeta(s, a) stayed at a = 1/2, 1/3, 1/4, 1/6 (+ integers), as in SymPy: (2**s - 1)*zeta(s) at the
    # half-integers, the multiplication theorem and the reflection formula for the others
    assert zeta(3, Rational(1, 2)) == 7*zeta(3) and zeta(2, Rational(1, 2)) == pi**2/2
    assert zeta(2, Rational(1, 4)) == pi**2 + 8*Catalan and zeta(2, Rational(3, 4)) == pi**2 - 8*Catalan
    assert zeta(3, Rational(1, 4)) == pi**3 + 28*zeta(3)
    orders = [Rational(1, 2), Rational(-1, 2), Rational(3, 2), Rational(7, 3), Integer(2), Integer(3), Integer(4),
              Integer(5), Integer(7), Integer(11)]
    shifts = [Rational(1, 2), Rational(5, 2), Rational(-3, 2), Rational(1, 3), Rational(2, 3), Rational(7, 3),
              Rational(-5, 3), Rational(1, 4), Rational(3, 4), Rational(-1, 4), Rational(9, 4), Rational(1, 6),
              Rational(5, 6), Rational(-11, 6), Rational(19, 6)]
    for s in orders:
        for a in shifts:
            value = zeta(s, a)
            closed = a.q == 2 or (isinstance(s, Integer) and (s.p % 2 == 1 or (s.p == 2 and a.q == 4)))
            assert closed == (not any(len(node.args) == 2 for node in value.atoms(Zeta))), (s, a, value)
            with working_precision(BITS):
                exact = mpmath.zeta(_number(s), _number(a))
            assert _agrees(value, lambda: exact), (s, a, value)
    # not at the pole, nor for a symbolic order (SymPy's zeta(s, 1/2) stays)
    order = Symbol('s')
    assert zeta(1, Rational(1, 2)) == zoo and isinstance(zeta(order, Rational(1, 2)), Zeta)
    assert isinstance(zeta(2, Rational(1, 3)), Zeta) and isinstance(zeta(4, Rational(1, 4)), Zeta)


def test_polylog_closed_forms_at_special_points() -> None:
    # polylog(3, 1/2), polylog(3, I), polylog(-2, 1/3), polylog(2, (1 + I)/2) stayed (SymPy keeps them; the
    # table had (1 - I)/2 but not its conjugate)
    five = sqrt(Integer(5))
    golden = (1 + five)/2
    cases: list[tuple[Expr, Expr]] = [
        (Integer(3), Rational(1, 2)), (Integer(3), (3 - five)/2), (Integer(2), (1 + I)/2), (Integer(2), golden),
        (Integer(2), (3 + five)/2)]
    cases += [(Integer(n), z) for n in (3, 5, 7, 9) for z in (I, -I)]
    cases += [(Integer(-m), z) for m in (2, 3, 7) for z in (Rational(1, 2), Rational(-1, 3), Integer(3), Integer(-2))]
    for s, z in cases:
        value = polylog(s, z)
        assert not value.atoms(PolyLog), (s, z, value)
        with working_precision(BITS):
            exact = mpmath.polylog(int(_number(s).real), _number(z))
        assert _agrees(value, lambda: exact), (s, z, value)
    assert _agrees(polylog(3, I), lambda: -3*mpmath.zeta(3)/32 + 1j*mpmath.pi**3/32)
    assert polylog(-2, Rational(1, 2)) == 6
    # no closed form: the node stays
    assert isinstance(polylog(4, I), PolyLog) and isinstance(polylog(2, Integer(3)), PolyLog)


def test_hyper_at_one_summed_as_gamma_quotients() -> None:
    # the value of a pFq at 1 was mpmath's extrapolation: 164 s at 50 digits for Watson's 3F2 below (excess 11/40),
    # NoConvergence for an excess 1/10 and for hyper((-5/4, 1/4, 3), (5/4, 7/4), 1); now the terms as quotients of
    # gamma functions, summed by their asymptotic expansion (concrete._evalf.gamma_quotient_sum)
    import time
    from sympy_extras.functions.special.hyper import Hyper
    g = mpmath.gamma
    one = Integer(1)
    a, b, c = Rational(1, 2), Rational(3, 4), Rational(2, 5)
    with working_precision(BITS):
        ma, mb, mc = _number(a), _number(b), _number(c)
        watson = g(0.5)*g(mc + 0.5)*g((ma + mb + 1)/2)*g(mc - (ma + mb - 1)/2) \
            / (g((ma + 1)/2)*g((mb + 1)/2)*g(mc - (ma - 1)/2)*g(mc - (mb - 1)/2))
    start = time.time()
    assert _agrees(Hyper((a, b, c), ((a + b + 1)/2, 2*c), one), lambda: watson)
    assert time.time() - start < 60
    assert _agrees(Hyper((Rational(-5, 4), Rational(1, 4), Integer(3)), (Rational(5, 4), Rational(7, 4)), one),
                   lambda: mpmath.mpf(81)/256 + 105*mpmath.pi/1024)
    assert _agrees(Hyper((one, one, one, one), (Integer(2), Integer(2), Integer(2)), one), lambda: mpmath.zeta(3))


def test_hyper_at_one_with_complex_parameters() -> None:
    # mpmath took 235 s at 50 digits for hyper((1/2 + I, 2/3, 3/4), (1, 17/12), 1) and 102 s for a Dixon 3F2 with
    # complex parameters; now Stirling's series of the terms summed with Hurwitz zeta functions
    import time
    from sympy_extras.functions.special.hyper import Hyper
    g = mpmath.gamma
    one = Integer(1)
    for a, b, c in ((Rational(1, 3) + I/5, Rational(1, 4), Rational(1, 5) - I/7),
                    (Rational(1, 2) + 3*I, Rational(1, 3), Rational(1, 4) + I)):
        with working_precision(BITS):
            ma, mb, mc = _number(a), _number(b), _number(c)
            dixon = g(1 + ma/2)*g(1 + ma - mb)*g(1 + ma - mc)*g(1 + ma/2 - mb - mc) \
                / (g(1 + ma)*g(1 + ma/2 - mb)*g(1 + ma/2 - mc)*g(1 + ma - mb - mc))
        start = time.time()
        assert _agrees(Hyper((a, b, c), (1 + a - b, 1 + a - c), one), lambda: dixon), (a, b, c)
        assert time.time() - start < 60
    a, b, c = Rational(1, 2) + I/2, Rational(3, 4), Rational(2, 5)
    with working_precision(BITS):
        ma, mb, mc = _number(a), _number(b), _number(c)
        watson = g(0.5)*g(mc + 0.5)*g((ma + mb + 1)/2)*g(mc - (ma + mb - 1)/2) \
            / (g((ma + 1)/2)*g((mb + 1)/2)*g(mc - (ma - 1)/2)*g(mc - (mb - 1)/2))
    assert _agrees(Hyper((a, b, c), ((a + b + 1)/2, 2*c), one), lambda: watson)
