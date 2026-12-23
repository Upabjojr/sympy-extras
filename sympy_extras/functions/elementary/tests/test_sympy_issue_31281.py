"""Regression tests for the findings of sympy/sympy#31281 in the
elementary functions which the ports shared with SymPy (T2, T3, H1-H6,
H9-H11, H13, H15, H16, C5, M1), the values checked against mpmath."""
from __future__ import annotations

from typing import Callable

import mpmath
import pytest

from sympy_extras.core import E, I, Integer, Rational, Symbol, nan, pi, zoo
from sympy_extras.core.evalf import to_complex
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.core.order import Order
from sympy_extras.functions import (LambertW, Min, Piecewise, Sinc, acos, acosh, acoth, acsc, acsch, asec, asech, asin,
                                    asinh, atanh, cosh, coth, csch, exp, lambertw, log, max_, min_, piecewise, sech,
                                    sinc, sinh, tanh)

x, a, b = Symbol('x'), Symbol('a'), Symbol('b')
r = Symbol('r', real=True)
n = Symbol('n', integer=True)

Function = Callable[[Expr], Expr]

INVERSES: list[tuple[Function, Callable[[complex], mpmath.mpc]]] = [
    (asec, mpmath.asec), (acsc, mpmath.acsc), (asinh, mpmath.asinh), (acosh, mpmath.acosh), (atanh, mpmath.atanh),
    (acoth, mpmath.acoth), (asech, mpmath.asech), (acsch, mpmath.acsch), (asin, mpmath.asin), (acos, mpmath.acos)]


def _without_order(e: Expr) -> Expr:
    return e.xreplace({o: Integer(0) for o in e.atoms(Order)})


def _series_error(f: Function, reference: Callable[[complex], mpmath.mpc], inner: Expr) -> float:
    step = Rational(1, 10**4)
    ours = to_complex(_without_order(f(inner).series(x, 0, 3)).subs(x, step))
    return abs(ours - complex(reference(to_complex(inner.subs(x, step)))))


@pytest.mark.parametrize('inner', [
    I*x, -x, -I*x, x*(-1 + I), x**2 - x,  # zero, from all the sides (T3, H3, H5)
    2*(1 + I*x)**2, (1 + x)*(2 + I*x), (x - 2)*(1 + I*x), (1 - I*x)**2/2,  # cuts, second order (H2)
    -1 + I*x, -1 - x, 1 + x, 1 - I*x,  # branch points (H4)
    I*(1 - x)**2, I/2 - x, I/2 + x, -I/2 - x, 2*I - x, 2*I + x])  # the cuts on the imaginary axis (H9)
def test_inverse_functions_on_their_cuts(inner: Expr) -> None:
    start = to_complex(inner.subs(x, 0))
    for f, reference in INVERSES:
        if start == 0 and f in (asech, acsch, asec, acsc):
            assert _series_error(f, reference, inner) < 1e-6, (f(inner), inner)
        else:
            assert _series_error(f, reference, inner) < 1e-5, (f(inner), inner)


def test_leading_terms_of_hyperbolic_functions_at_their_zeros() -> None:
    """H1: 0 or zoo where the argument tends to a multiple of I*pi/2."""
    step = Rational(1, 10**5)
    for f in (sinh, cosh, tanh, coth, sech, csch):
        for base in (I*pi, -I*pi, 2*I*pi, I*pi/2, -I*pi/2, 3*I*pi/2):
            e = f(base + x)
            lead = e.as_leading_term(x)
            assert lead != 0 and lead != zoo and not lead.has(nan)
            quotient = to_complex(lead.subs(x, step)) / to_complex(e.subs(x, step))
            assert abs(quotient - 1) < 1e-4, (e, lead)
    assert limit(x*csch(log(x - 1)), x, 0) == 1
    assert limit(x*tanh(I*pi*exp(I*x)/2), x, 0) == -2/pi


def test_sinc_of_half_periods() -> None:
    """T2: the formula for odd multiples was taken for every integer."""
    half = sinc(n*pi/2)
    assert half == Sinc(n*pi/2)
    for value in range(-4, 5):
        reference = 1 if value == 0 else mpmath.sin(value*mpmath.pi/2)/(value*mpmath.pi/2)
        assert abs(to_complex(half.subs(n, value)) - reference) < 1e-12
    assert half.is_zero is None


def test_lambertw_below_the_cut() -> None:
    """H10, H11: the branch taken from the other side of the cut."""
    step = Rational(1, 10**6)
    for inner in (-1 + I*x, -1 - I*x, -2 - x*(1 + I), Rational(-1, 5) - I*x, 1 + x):
        for branch in (-1, 0, 1, 2):
            lead = lambertw(inner, Integer(branch)).as_leading_term(x)
            value = complex(mpmath.lambertw(to_complex(inner.subs(x, step)), branch))
            assert abs(to_complex(lead) - value) < 1e-4, (inner, branch, lead)


def test_facts_of_lambertw_exp_and_log() -> None:
    """H6, H13, H15."""
    assert LambertW(Rational(-1, 5), Integer(-1)).is_real is not False
    assert abs(complex(mpmath.lambertw(-0.2, -1)).imag) < 1e-15
    assert LambertW(-1/E, Integer(-1)).is_extended_real is True
    assert LambertW(r, Integer(-1)).is_extended_real is None
    assert LambertW(r, Integer(1)).is_finite is None  # -oo at 0
    end = Symbol('end', extended_real=True)
    assert exp(end).is_zero is None and exp(end).is_positive is None  # 0 at -oo
    assert exp(end).is_extended_nonnegative is True
    assert exp(r).is_positive is True


def test_asinh_as_atanh_on_the_imaginary_axis() -> None:
    """H16: the wrong side of the cut for abs(im(x)) > 1."""
    for point in (2*I, -2*I, 3*I/2, I/2, 2 + I, -2 + 3*I, Integer(-3), Rational(1, 100) - 2*I):
        value = to_complex(asinh(x).rewrite('atanh').subs(x, point))
        assert abs(value - complex(mpmath.asinh(to_complex(point)))) < 1e-12, point


def test_facts_of_a_partial_piecewise() -> None:
    """C5: nan where no condition holds, so no fact follows."""
    partial = piecewise((Integer(0), x < -3))
    assert partial.is_zero is None and partial.is_real is None and partial.is_finite is None
    assert piecewise((Integer(1), x > 0), (Integer(2), True)).is_positive is True
    assert isinstance(partial, Piecewise)


def test_nested_extrema_keep_their_arguments() -> None:
    """M1: an argument which can be the extremum was dropped, by a number
    found inside of another one."""
    c = Symbol('c')
    cases = [min_(Integer(2), max_(Rational(-1, 2), max_(a, min_(-1, b))), max_(0, a)),
             max_(Integer(1), min_(a, max_(5, b)), min_(3, c)), min_(3, max_(2, min_(-1, b))), min_(a, max_(2, b), 5)]
    direct: list[Callable[[int, int, int], float]] = [
        lambda p, q, s: min(2, max(-0.5, max(p, min(-1, q))), max(0, p)),
        lambda p, q, s: max(1, min(p, max(5, q)), min(3, s)), lambda p, q, s: min(3, max(2, min(-1, q))),
        lambda p, q, s: min(p, max(2, q), 5)]
    for e, reference in zip(cases, direct):
        for p in (-7, -1, 0, 2, 4, 9):
            for q in (-7, -1, 0, 2, 4, 9):
                for s in (-7, 2, 9):
                    assert to_complex(e.subs({a: p, b: q, c: s})) == reference(p, q, s), (e, p, q, s)
    assert isinstance(cases[3], Min)
