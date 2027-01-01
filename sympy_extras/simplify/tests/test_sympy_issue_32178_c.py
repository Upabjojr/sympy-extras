"""Regression tests of the items of sympy/sympy#32178 (meijerint and
hyperexpand, group C: ``hyperexpand`` of ``hyper`` and ``meijerg``) which
the port shared. The expansions are compared with mpmath's values of the
functions at the same points (``mpmath.hyper``; ``mpmath.meijerg`` at 30
digits, whose argument is a complex number of the principal argument),
not with the code under test."""
from __future__ import annotations

import mpmath

from sympy_extras.core import Float, I, Integer, Rational, Symbol, pi
from sympy_extras.core._precision import working_digits
from sympy_extras.core.expr import Expr, ExprLike, to_expr
from sympy_extras.functions import exp_polar, hyper, log, meijerg
from sympy_extras.functions.special.hyper import Hyper, MeijerG
from sympy_extras.simplify.hyperexpand import hyperexpand

R = Rational
x, z = Symbol('x'), Symbol('z')


def _value(e: ExprLike) -> complex:
    return complex(to_expr(e).evalf(25))


def _close(found: complex, want: complex, tolerance: float = 1e-12) -> bool:
    return abs(found - want) <= tolerance*max(1.0, abs(want))


def _mp(values: list[ExprLike]) -> list[mpmath.mpf]:
    return [mpmath.mpf(_value(v).real) for v in values]


def _meijerg(an: list[ExprLike], ap: list[ExprLike], bm: list[ExprLike], bq: list[ExprLike], w: complex,
             series: int = 0) -> complex:
    """mpmath's G-function at the complex number ``w`` (principal
    argument), 30 digits; ``series`` as mpmath's when nonzero."""
    with working_digits(30):
        lists = ([_mp(an), _mp(ap)], [_mp(bm), _mp(bq)])
        if series:
            return complex(mpmath.meijerg(lists[0], lists[1], mpmath.mpc(w), series=series))
        return complex(mpmath.meijerg(lists[0], lists[1], mpmath.mpc(w)))


def test_hh1_symbols_of_the_argument_are_not_taken_for_positive() -> None:
    # sympy/sympy#32178 HH1: hyper((-1/2,), (), 1 - x**2) was x (-2/5 at x = -2/5, the value 2/5), the
    # expansion with x taken for polar turned sqrt(x**2) into x; hyper((1, 1/2), (2,), 1 - x**2) was
    # -2*x/(1 - x**2) + 2/(1 - x**2), and those of 1/x and x/(x - 1) were on another sheet for x < 0
    cases: list[tuple[list[ExprLike], list[ExprLike], Expr]] = [
        ([-R(1, 2)], [], 1 - x**2), ([1, 1], [R(3, 2)], 1 - x**2), ([1, R(1, 2)], [2], 1 - x**2),
        ([-R(1, 2)], [], x + 1), ([1], [R(4, 3)], x**2), ([R(1, 3)], [R(2, 3)], x**2), ([1], [R(4, 3)], 1/x),
        ([1], [R(4, 3)], x/(x - 1))]
    for ap, bq, argument in cases:
        expanded = hyperexpand(hyper(ap, bq, argument))
        assert not expanded.has(Hyper)
        for point in (-R(2, 5), -R(5, 2), R(3, 7), R(1, 5) + I/2):
            want = complex(mpmath.hyper(_mp(ap), _mp(bq), mpmath.mpc(_value(argument.subs(x, point)))))
            assert _close(_value(expanded.subs(x, point)), want), (ap, bq, argument, point)
    # a symbol declared negative
    n = Symbol('n', negative=True)
    expanded = hyperexpand(hyper([-R(1, 2)], [], n + 1))
    assert _close(_value(expanded.subs(n, -R(3, 10))), _value(R(3, 10)**R(1, 2)))


def test_hh2_convergent_series_at_one_are_not_nan() -> None:
    # sympy/sympy#32178 HH2: nan, the closed form at the polar 1 had (1 - exp_polar(0))*HyperRep_power1(-1/2, ...)
    cases: list[tuple[list[ExprLike], list[ExprLike], Expr]] = [
        ([3, -R(1, 2), -R(1, 2)], [R(1, 2), 2], 5*pi/8), ([2, -R(1, 2), -R(1, 2)], [R(1, 2), 1], 3*pi/4),
        ([4, -R(1, 2), -R(1, 2)], [R(1, 2), 3], 7*pi/12)]
    for ap, bq, want in cases:
        found = hyperexpand(hyper(ap, bq, 1))
        assert found == want
        assert _close(_value(found), complex(mpmath.hyper(_mp(ap), _mp(bq), 1)))


def test_hg1_numbers_on_the_axes_are_on_their_principal_sheet() -> None:
    # sympy/sympy#32178 HG1: meijerg((), (), (1/3,), (), I) was -I*exp(-I), meijerg((1/3,), (), (), (), -I)
    # -exp(-I): the polar -1 of Slater's series times the plain number, lifted again by polarify
    cases: list[tuple[list[ExprLike], list[ExprLike], list[ExprLike], list[ExprLike], Expr]] = [
        ([1, 1], [], [1], [0], Integer(-2)), ([], [], [R(1, 2)], [0], Integer(-1)), ([], [], [R(1, 3)], [], Integer(-2)),
        ([], [], [R(1, 3)], [], I), ([R(1, 3)], [], [], [], -I), ([], [], [R(1, 3)], [], -I),
        ([1, 0], [], [], [-1], Integer(-3))]
    for an, ap, bm, bq, w in cases:
        found = hyperexpand(meijerg(an, ap, bm, bq, w))
        assert not found.has(MeijerG)
        assert _close(_value(found), _meijerg(an, ap, bm, bq, _value(w))), (an, ap, bm, bq, w)
    # the closed forms: (I)**(1/3)*exp(-I) and (-I)**(-2/3)*exp(-I)
    assert _close(_value(hyperexpand(meijerg([], [], [R(1, 3)], [], I))), complex(mpmath.expj(mpmath.pi/6 - 1)))
    assert _close(_value(hyperexpand(meijerg([R(1, 3)], [], [], [], -I))), complex(mpmath.expj(mpmath.pi/3 - 1)))


def test_hg2_negative_argument_expanded_at_infinity() -> None:
    # sympy/sympy#32178 HG2: meijerg((1/3,), (), (), (), -x) was exp(1/x)*exp(2*I*pi/3)/x**(2/3), the value at
    # x*exp_polar(-I*pi): 1/(-x) was lifted to exp_polar(I*pi)/x
    cases: list[tuple[list[ExprLike], list[ExprLike], list[ExprLike], list[ExprLike]]] = [
        ([R(1, 3)], [], [], []), ([R(1, 2)], [], [R(1, 3)], []), ([], [], [R(1, 3)], [])]
    for an, ap, bm, bq in cases:
        found = hyperexpand(meijerg(an, ap, bm, bq, -x))
        for v in (R(2, 5), R(5, 2)):
            assert _close(_value(found.subs(x, v)), _meijerg(an, ap, bm, bq, -_value(v).real)), (an, ap, bm, bq, v)
    # the closed form w**(-2/3)*exp(-1/w) at w = -2/5
    want = _value((-R(2, 5))**(-R(2, 3)))*complex(mpmath.exp(2.5))
    assert _close(_value(hyperexpand(meijerg([R(1, 3)], [], [], [], -x)).subs(x, R(2, 5))), want)


def test_hg3_minus_i_times_x_is_lifted_as_one_number() -> None:
    # sympy/sympy#32178 HG3: -I*x was lifted to x*exp_polar(3*I*pi/2), factor by factor: the results were off by
    # exp(2*I*pi/3) and on the next sheet, and elliptic_k(x*exp_polar(3*I*pi/2)) had no numerical value
    cases: list[tuple[list[ExprLike], list[ExprLike], list[ExprLike], list[ExprLike], Expr, Expr]] = [
        ([], [], [R(1, 3)], [], -I*x, Integer(2)), ([R(1, 3)], [], [0], [], -I*x, R(5, 2)),
        ([R(1, 3)], [], [0], [], -I*x, R(1, 2)), ([R(1, 3)], [], [], [], I*x, Integer(2))]
    for an, ap, bm, bq, argument, v in cases:
        found = hyperexpand(meijerg(an, ap, bm, bq, argument)).subs(x, v)
        assert _close(_value(found), _meijerg(an, ap, bm, bq, _value(argument.subs(x, v)))), (an, ap, bm, bq, v)
    upper: list[list[ExprLike]] = [[R(1, 2), R(1, 2)], [-R(1, 2), R(1, 2)]]
    for ap in upper:
        found = hyperexpand(hyper(ap, [1], -I*x)).subs(x, R(3, 10))
        assert _close(_value(found), complex(mpmath.hyper(_mp(ap), [1], mpmath.mpc(0, -0.3)))), ap


def test_hg5_undecided_continuity_condition_is_kept() -> None:
    # sympy/sympy#32178 HG5: 0 for a symbolic a; the value at 1 is 0 for re(a) > 1 only (1 - z)**(a - 1)/gamma(a)
    # inside the disc, 0 outside: a jump at a = 1, unbounded at a = 1/2
    a, p = Symbol('a'), Symbol('p', positive=True)
    for found, s in ((hyperexpand(meijerg([], [a], [0], [], 1)), a), (hyperexpand(meijerg([], [p], [0], [], 1)), p),
                     (hyperexpand(meijerg([a], [], [], [0], 1)), a)):
        assert found != 0
        assert found.subs(s, 3) == 0
        assert found.subs(s, 1).has(MeijerG) and found.subs(s, R(1, 2)).has(MeijerG)


def test_hg6_polar_numbers_are_not_negative() -> None:
    # sympy/sympy#32178 HG6 (the expansion): 2*exp_polar(I*pi) was taken for a negative number and lifted once
    # more: log(1 + z) there was 3*I*pi, and meijerg((1/3,), (), (1/4,), (), 2*exp_polar(I*pi)) was real
    assert hyperexpand(meijerg([1, 1], [], [1], [0], 2*exp_polar(I*pi))) == I*pi
    assert hyperexpand(meijerg([1, 1], [], [1], [0], 2*exp_polar(-I*pi))) == -I*pi
    assert _close(_value(hyperexpand(meijerg([1, 1], [], [1], [0], 2*exp_polar(2*I*pi)))), _value(log(3) + 2*pi*I))
    for w, want in ((2*exp_polar(I*pi), -2 + 1e-40j), (2*exp_polar(-I*pi), -2 - 1e-40j)):
        found = hyperexpand(meijerg([R(1, 3)], [], [R(1, 4)], [], w))
        assert _close(_value(found), _meijerg([R(1, 3)], [], [R(1, 4)], [], want, series=2))


def test_hg8_negative_symbol_and_numbers_on_the_cut() -> None:
    # sympy/sympy#32178 HG8: (1 + 1/zn)**(5/3)*gamma(-5/3) for a negative zn, the complex conjugate of the value
    # for -1 < zn < 0
    zn = Symbol('zn', negative=True)
    found = hyperexpand(meijerg([1], [], [-R(5, 3)], [], zn))
    assert not found.has(MeijerG)
    for v in (-R(2, 5), -R(9, 10), Integer(-3)):
        assert _close(_value(found.subs(zn, v)), _meijerg([1], [], [-R(5, 3)], [], _value(v).real)), v
    # the expansion at infinity of a function with p = q and delta = 1 at -2/5, on the edge of the sector of its
    # continuation, had elliptic_k(5/2) on its cut: the complex conjugate of the value (now no expansion, or
    # the value of the series at 0)
    edge: list[tuple[list[ExprLike], list[ExprLike], list[ExprLike]]] = [
        ([-R(1, 2)], [0, R(1, 2)], [0, -2, 1]), ([1], [R(7, 3), R(5, 2)], [3, 2, R(1, 2)])]
    for an, ap, bm in edge:
        found = hyperexpand(meijerg(an, ap, bm, [], -R(2, 5)))
        assert found.has(MeijerG) or _close(_value(found), _meijerg(an, ap, bm, [], -0.4, series=1))
    # on the unit circle neither series converges and the continuation stays: 4, the limit from both sides
    # (mpmath at 0.999999 and 1.000001 times exp(+-0.99999*I*pi))
    assert hyperexpand(meijerg([0, R(1, 2), R(1, 2)], [], [0], [-1, 0], -1)) == 4


def test_hg12_float_parameters() -> None:
    # sympy/sympy#32178 HG12: ValueError: Cannot decrement unit lower index (SymPy); hyper((1, 1.0), (2,), z)
    # was nan here
    for f, want in ((meijerg([Float(1.0), Float(1.0)], [], [Float(1.0)], [Float(0.0)], z), mpmath.log(1.5)),
                    (hyper([1, Float(1.0)], [2], z), 2*mpmath.log(2)),
                    (hyper([Float(1.0), Float(1.0)], [Float(2.0)], z), 2*mpmath.log(2)),
                    (hyper([Float(0.5), Float(1.0)], [Float(1.5)], z), mpmath.hyp2f1(0.5, 1, 1.5, 0.5))):
        found = hyperexpand(f)
        assert not found.has(Hyper, MeijerG), f
        assert _close(_value(found.subs(z, R(1, 2))), complex(want), 1e-12), f
    found = hyperexpand(meijerg([], [Float(1.0)], [Float(0.0), Float(0.0)], [], z))
    assert found.has(MeijerG) or _close(_value(found.subs(z, R(1, 2))), _meijerg([], [1], [0, 0], [], 0.5))
