"""The expansions of meijerg and hyper at 0 and at infinity (the residues of
the Mellin–Barnes integral, the exponential expansions) and their
numerical values by the Mellin–Barnes integral, checked against mpmath's
values of the functions."""
from __future__ import annotations

import mpmath

from sympy_extras.core import EulerGamma, I, Integer, Rational, Symbol, oo, pi
from sympy_extras.core.add import Add
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import MeijerG, hyper, meijerg
from sympy_extras.functions.elementary.exponential import exp, log
from sympy_extras.functions.special.gamma_functions import gamma
from sympy_extras.functions.special._meijerg_numeric import mellin_barnes_value

x = Symbol('x', positive=True)
y = Symbol('y', positive=True)
R = Rational


def without_orders(e: Expr) -> Expr:
    """``e`` with its order terms (at any depth) taken for 0."""
    rules = {o: Integer(0) for o in e.atoms(Order)}
    found = e.xreplace(rules)
    assert isinstance(found, Expr)
    return found


def relative_error(f: Expr, g: Expr, point: Expr) -> float:
    """``|f - g|/|f|`` at ``x = point`` (100 bits)."""
    u = numeric_value(as_expr(f.subs(x, point)), 100)
    v = numeric_value(as_expr(without_orders(g).subs(x, point)), 100)
    assert u is not None and v is not None
    return float(abs(u - v)/abs(u))


def as_expr(e: object) -> Expr:
    assert isinstance(e, Expr)
    return e


def test_meijerg_series_at_zero_without_a_closed_form() -> None:
    g = meijerg([R(1, 3)], [R(1, 2)], [R(1, 7), R(2, 9)], [R(1, 5)], x)
    s = g.series(x, 0, 1)
    # the series was meijerg(((1/3,), (1/2,)), ((1/7, 2/9), (1/5,)), 0) + O(x), the value at 0 of a function
    # which vanishes there taken for its constant term
    assert not s.removeO().has(MeijerG)
    lead = x**R(1, 7)*gamma(R(5, 63))*gamma(R(17, 21))/(gamma(R(5, 14))*gamma(R(33, 35)))
    second = x**R(2, 9)*gamma(R(-5, 63))*gamma(R(8, 9))/(gamma(R(5, 18))*gamma(R(46, 45)))
    assert (s.removeO() - lead - second).expand() == 0
    # (the rest is of the order x, x**(6/7) against the first term)
    assert relative_error(g, s, R(1, 1000)) < 1e-2
    assert relative_error(g, s, R(1, 10**5)) < 1e-4
    assert relative_error(g, g.series(x, 0, 2), R(1, 1000)) < 1e-5
    # its leading term recursed without end (the closed form of hyperexpand is the function itself)
    assert g.as_leading_term(x) == lead


def test_meijerg_series_with_logarithms() -> None:
    # 2*besselk(0, 2*sqrt(x)): a double pole at s = 0, 1, ...
    g = meijerg([], [], [0, 0], [], x)
    s = g.series(x, 0, 2)
    expected = -log(x) - 2*EulerGamma + x*(-log(x) - 2*EulerGamma + 2)
    assert (s.removeO() - expected).expand() == 0
    assert relative_error(g, s, R(1, 1000)) < 1e-4
    # a triple pole, and poles of the order 2 and 3 from parameters differing by an integer
    for h in [meijerg([], [], [0, 0, 0], [], x), meijerg([R(1, 3)], [R(1, 2)], [R(1, 7), R(8, 7), R(1, 7)], [R(1, 5)], x)]:
        series = h.series(x, 0, 2)
        assert not series.removeO().has(MeijerG)
        assert relative_error(h, series, R(1, 1000)) < 1e-4
        assert relative_error(h, series, R(1, 10**5)) < 1e-8
    # a pole cancelled by a zero of the denominator: meijerg(((), (3/2,)), ((0, 1), (1/2,)), x)
    h = meijerg([], [R(3, 2)], [1, 0], [R(1, 2)], x)
    assert relative_error(h, h.series(x, 0, 2), R(1, 10**4)) < 1e-6


def test_meijerg_limits_at_infinity() -> None:
    # p > q, p = q, p < q (delta > 0): the residues on the left; these limits stayed unevaluated, after 30 s
    cases = [(meijerg([R(1, 3), R(1, 5)], [], [R(1, 7)], [], x), gamma(R(2, 15))*gamma(R(17, 21))),
             (meijerg([R(1, 3)], [R(1, 5)], [R(1, 7)], [R(2, 7)], x), gamma(R(17, 21))/(gamma(R(1, 21))*gamma(R(13, 15)))),
             (meijerg([R(1, 3)], [], [R(1, 7), R(2, 9)], [], x), gamma(R(17, 21))*gamma(R(8, 9)))]
    for g, value in cases:
        assert limit(x**R(2, 3)*g, x, oo) == value
        s = g.subs(x, 1/y).series(y, 0, 2).removeO().subs(y, 1/x)
        assert isinstance(s, Expr)
        assert relative_error(g, s, Integer(1000)) < 1e-4


def test_exponentially_small_meijerg_at_infinity() -> None:
    # G^{2,0}_{0,2}(x | 1/7, 2/9) = 2*x**(23/126)*besselk(1/7 - 2/9, 2*sqrt(x)): no residue on the left, the
    # exponential expansion of Luke 5.7
    g = meijerg([], [], [R(1, 7), R(2, 9)], [], x)
    lead = g.subs(x, 1/y).as_leading_term(y)
    assert lead == pi**R(1, 2)*y**R(17, 252)*exp(-2/y**R(1, 2))
    s = g.subs(x, 1/y).series(y, 0, 3)
    approximation = without_orders(s).subs(y, 1/x)
    assert isinstance(approximation, Expr)
    with mpmath.workdps(30):
        for point in [10**4, 10**6]:
            exact = 2*mpmath.mpf(point)**(mpmath.mpf(23)/126)*mpmath.besselk(mpmath.mpf(1)/7 - mpmath.mpf(2)/9,
                                                                            2*mpmath.sqrt(point))
            value = numeric_value(as_expr(approximation.subs(x, Integer(point))), 100)
            assert value is not None
            assert abs(value - exact) < 1e-6*abs(exact)


def test_hyper_at_infinity() -> None:
    # p = q + 1: the expansion of DLMF 16.8.8 (the leading term was NotImplementedError)
    h = hyper([R(1, 3), R(1, 5)], [R(5, 4)], -1/x)
    assert h.as_leading_term(x) == x**R(1, 5)*gamma(R(2, 15))*gamma(R(5, 4))/(gamma(R(1, 3))*gamma(R(21, 20)))
    g = hyper([R(1, 3), R(1, 5)], [R(5, 4)], -x)
    s = g.subs(x, 1/y).series(y, 0, 3).subs(y, 1/x)
    assert isinstance(s, Expr)
    assert relative_error(g, s, Integer(1000)) < 1e-5
    # on the cut, the limit from below as mpmath's value (the limit stayed unevaluated)
    found = limit(x**R(1, 5)*hyper([R(1, 3), R(1, 5)], [R(5, 4)], x), x, oo)
    expected = exp(-I*pi/5)*gamma(R(2, 15))*gamma(R(5, 4))/(gamma(R(1, 3))*gamma(R(21, 20)))
    difference = numeric_value(found - expected, 60)
    assert difference is not None and abs(difference) < 1e-12
    cut = hyper([R(1, 3), R(1, 5)], [R(5, 4)], x)
    s = cut.subs(x, 1/y).series(y, 0, 3).subs(y, 1/x)
    assert isinstance(s, Expr)
    approximation = numeric_value(as_expr(without_orders(s).subs(x, Integer(1000))), 100)
    with mpmath.workdps(30):
        value = mpmath.hyp2f1(mpmath.mpf(1)/3, mpmath.mpf(1)/5, mpmath.mpf(5)/4, 1000)
    assert approximation is not None and abs(value - approximation) < 1e-6*abs(value)
    # p <= q at +oo: the exponential expansion E(z) of DLMF 16.11.4 with its coefficients
    for upper, lower in [([R(1, 3)], [R(5, 4), R(7, 3)]), ([], [R(5, 4), R(7, 3)]), ([R(1, 3)], [R(5, 4)])]:
        f = hyper(upper, lower, x)
        s = f.subs(x, 1/y).series(y, 0, 3).subs(y, 1/x)
        assert isinstance(s, Expr)
        assert relative_error(f, s, Integer(10**4)) < 1e-5
    # p = q at -oo and p = q - 1 at -oo (the algebraic part above the waves)
    for upper, lower in [([R(1, 3)], [R(5, 4)]), ([R(1, 3)], [R(5, 4), R(7, 3)])]:
        f = hyper(upper, lower, -x)
        lead = f.subs(x, 1/y).as_leading_term(y).subs(y, 1/x)
        assert isinstance(lead, Expr)
        assert relative_error(f, lead, Integer(10**4)) < 1e-3


def test_meijerg_at_its_singular_point() -> None:
    # G^{2,2}_{2,2}(z | a1, a2; b1, b2) = C*z**b1*hyper((1 - a1 + b1, 1 - a2 + b1), (2 - a1 - a2 + b1 + b2,), 1 - z)
    # (checked against mpmath at 1/2 and 2); mpmath has nan at its singular point 1, and the Mellin-Barnes
    # integral the value
    a1, a2, b1, b2 = R(1, 3), R(1, 5), R(1, 7), R(2, 7)
    g = meijerg([a1, a2], [], [b1, b2], [], Integer(1))
    closed = gamma(1 - a1 + b1)*gamma(1 - a1 + b2)*gamma(1 - a2 + b1)*gamma(1 - a2 + b2)/gamma(2 - a1 - a2 + b1 + b2)
    for point in [R(1, 2), Integer(2)]:
        other = closed*point**b1*hyper([1 - a1 + b1, 1 - a2 + b1], [2 - a1 - a2 + b1 + b2], 1 - point)
        u, v = numeric_value(meijerg([a1, a2], [], [b1, b2], [], point), 60), numeric_value(other, 60)
        assert u is not None and v is not None and abs(u - v) < 1e-12
    value, other_value = numeric_value(g, 60), numeric_value(closed, 60)
    assert value is not None and other_value is not None
    assert abs(value - other_value) < 1e-12
    assert value.imag == 0


def test_meijerg_pairs_cancelled_before_mpmath() -> None:
    # mpmath.meijerg([[], [1]], [[1/2, 1, -1/2, 0], [1]], w) is -2.599 (its perturbation of the parameters
    # which differ by integers breaks the pair a = b = 1, which cancels in the integrand); the function is that
    # of the lists without the pair, -2.0547, which is also the value of its Mellin-Barnes integral
    w = R(17, 10)**4/256
    value = numeric_value(meijerg([], [1], [R(1, 2), 1, R(-1, 2), 0], [1], w), 60)
    reduced = numeric_value(meijerg([], [], [R(1, 2), R(-1, 2), 0], [1], w), 60)
    assert value is not None and reduced is not None
    assert abs(value - reduced) < 1e-12
    with mpmath.workprec(60):
        integral = mellin_barnes_value([], [mpmath.mpc(1)], [mpmath.mpc(0.5), mpmath.mpc(1), mpmath.mpc(-0.5), mpmath.mpc(0)],
                                       [mpmath.mpc(1)], mpmath.mpf(17)**4/(mpmath.mpf(10)**4*256), mpmath.mpf(0), 60)
    assert integral is not None and abs(integral - value) < 1e-12
    assert abs(value - mpmath.mpf('-2.0547118579233')) < 1e-10


def test_mellin_barnes_values() -> None:
    mpc, mpf = mpmath.mpc, mpmath.mpf
    third, fifth, seventh = mpf(1)/3, mpf(1)/5, mpf(1)/7
    with mpmath.workprec(60):
        # a line which separates the poles; one which does not (the poles of gamma(1 - a + s) from 5/4 on are on
        # the right of those of gamma(b - s) at 0 and 1/3: residues on circles)
        cases: list[tuple[list[mpmath.mpc], list[mpmath.mpc], list[mpmath.mpc], list[mpmath.mpc], mpmath.mpf]] = [
                 ([], [], [mpc(0), mpc(0)], [], mpf(4)),
                 ([mpc(mpf(9)/4)], [], [mpc(third), mpc(0)], [], mpf(2)),
                 ([mpc(third)], [mpc(fifth)], [mpc(seventh), mpc(2*seventh)], [], mpf(1)/2)]
        for an, aother, bm, bother, z in cases:
            value = mellin_barnes_value(an, aother, bm, bother, z, mpf(0), 60)
            expected = mpmath.meijerg([an, aother], [bm, bother], z)
            assert value is not None and abs(value - expected) < 1e-14*abs(expected)
    # the edge |arg(z)| = delta*pi of a function with p = q is refused
    assert mellin_barnes_value([mpc(2)], [], [mpc(0.5)], [], mpf(1)/2, mpmath.pi, 53) is None


def test_meijerg_vanishing_beyond_the_unit_circle() -> None:
    # G^{1,0}_{1,1}(z | a; b) = z**b*(1 - z)**(a - b - 1)/gamma(a - b) for |z| < 1 and 0 for |z| > 1: no residue on
    # the left
    g = meijerg([], [R(5, 2)], [R(1, 3)], [], x)
    assert g.subs(x, 1/y).as_leading_term(y) == 0
    value = numeric_value(as_expr(g.subs(x, Integer(3))), 60)
    assert value is not None and abs(value) < 1e-15
    assert isinstance(Add.make_args(g.series(x, 0, 2).removeO())[0], Expr)


def test_hyper_near_one_by_the_integral() -> None:
    # 3F2(1/2, 1/2, 1/2; 1, 1; exp(I*pi/100)): mpmath's sum took 45 s and raised NoConvergence, so evalf had no
    # value; the Mellin-Barnes integral of G^{1,3}_{3,3}(-z) agrees with mpmath inside the disc
    value = numeric_value(hyper([R(1, 2)]*3, [1, 1], exp(I*pi/100)), 53)
    assert value is not None and abs(value - mpmath.mpc('1.31399701747935', '0.0671867445058878')) < 1e-12
    w = mpmath.mpf('0.9')*mpmath.expjpi(mpmath.mpf(1)/100)
    inside = numeric_value(hyper([R(1, 2)]*3, [1, 1], R(9, 10)*exp(I*pi/100)), 53)
    assert inside is not None and abs(inside - mpmath.hyper([0.5]*3, [1, 1], w)) < 1e-12
