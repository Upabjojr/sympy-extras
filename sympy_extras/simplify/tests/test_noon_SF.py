"""Noon round, task SF: hyperexpand at the special points 1 and -1."""
from __future__ import annotations

from sympy_extras._numeric import reliable_complex
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.numbers import NaN, zoo
from sympy_extras.functions import hyper
from sympy_extras.core.basic import Basic
from sympy_extras.functions.elementary.exponential import ExpPolar
from sympy_extras.functions.special.hyper import Hyper
from sympy_extras.simplify.hyperexpand import hyperexpand


def test_kummer_sum_of_a_terminating_series() -> None:
    # hyperexpand(hyper((-n, b), (1 - n - b,), -1)) for an integer n >= 0 was Kummer's gamma(1 - n/2)*gamma(1 - b -
    # n)/(gamma(1 - n)*gamma(1 - b - n/2)), nan at every even n > 0 (the value is 2/(b + 1) at n = 2), SymPy's
    # formula for a negative integer being used only when n was known positive
    b = Symbol('b')
    for n in (Symbol('n', integer=True, nonnegative=True), Symbol('m', integer=True, positive=True)):
        closed = hyperexpand(hyper([-n, b], [1 - n - b], -1))
        assert not closed.atoms(Hyper)
        for k in range(7):
            for value in (Rational(2, 7), Rational(-13, 5)):
                if k == 0 and n.is_positive:
                    continue
                direct = reliable_complex(hyper([-k, value], [1 - k - value], -1), 30)
                values: dict[Basic, Basic] = {n: Integer(k), b: value}
                found = reliable_complex(closed.subs(values), 30)
                assert found is not None and direct is not None and abs(found - direct) < 1e-20, (n, k, value)


def test_no_polar_one_in_values_at_one() -> None:
    # hyperexpand(hyper((a, b, 1), (c, 2), 1)) had factors exp_polar(0)
    a, b, c = Symbol('a'), Symbol('b'), Symbol('c')
    closed = hyperexpand(hyper([a, b, 1], [c, 2], 1))
    assert not closed.has(ExpPolar) and not closed.atoms(Hyper)
    found = reliable_complex(closed.subs({a: Rational(1, 3), b: Rational(1, 4), c: Integer(3)}), 30)
    direct = reliable_complex(hyper([Rational(1, 3), Rational(1, 4), 1], [3, 2], 1), 30)
    assert found is not None and direct is not None and abs(found - direct) < 1e-20


def test_divergent_series_at_one_on_the_line() -> None:
    # an excess of real part 0 but not 0: the function is bounded next to 1 with no limit (nan), it was zoo
    assert isinstance(hyperexpand(hyper([Rational(1, 2), 1], [Rational(3, 2) + I], 1)), NaN)
    assert hyperexpand(hyper([Rational(1, 2), 1], [Rational(3, 2)], 1)) == zoo
    assert hyperexpand(hyper([Rational(1, 2), 1], [Rational(1, 3)], 1)) == zoo


def test_watson_sum_with_a_plus_b_shifted_by_an_odd_integer() -> None:
    # hyper((-7/6, 3/2, 9/4), (1/6, 9/2), 1), b + 1 from Watson's 3F2(a, b, c; (a + b + 1)/2, 2*c; 1) at a = -7/6,
    # b = 1/2, c = 9/4, stayed: the lattice of the theorem's symbols fixed by the upper parameters does not hold
    # the functions whose a + b is shifted by an odd integer
    ap, bq = [Rational(-7, 6), Rational(3, 2), Rational(9, 4)], [Rational(1, 6), Rational(9, 2)]
    closed = hyperexpand(hyper(ap, bq, 1))
    assert not closed.atoms(Hyper)
    found, direct = reliable_complex(closed, 30), reliable_complex(Hyper(ap, bq, Integer(1)), 30)
    assert found is not None and direct is not None and abs(found - direct) < 1e-20
