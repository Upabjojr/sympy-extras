"""Series round, task LM: the limit front end (``core/limits.py``,
``series/limitcases.py``, ``limitrules.py``, ``oscillation.py``,
``branchcuts.py``).

Every value is checked against the expression itself, evaluated by mpmath
(through the core's ``numeric_value``) at points ever closer to the limit
point along the direction of the approach, or, for the bounds of an
oscillation, against the values at many points of a few periods far out."""
from __future__ import annotations

import mpmath
import pytest

from sympy_extras.core import Expr, I, Integer, Rational, Symbol, oo, pi, sqrt, zoo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import Limit, limit
from sympy_extras.functions import (Ei, LambertW, acos, acosh, acoth, asin, atan, atanh, conjugate, elliptic_k,
                                    exp, expint, gamma, lambertw, log, loggamma, polylog, sin, sqrt as sqrt_)

x = Symbol('x')
a = Symbol('a', real=True)
p = Symbol('p', positive=True)


def _along(e: Expr, z0: Expr, d: Expr, value: Expr) -> None:
    """``e`` at ``z0 + d*t`` for ``t = 10**-12, 10**-24`` is ever closer to
    ``value`` (``-oo``, ``oo``: its real part grows to that infinity)."""
    errors: list[mpmath.mpf] = []
    sizes: list[mpmath.mpf] = []
    for k in (12, 24):
        at = numeric_value(e.subs(x, z0 + d*Rational(1, 10**k)), 100)
        assert at is not None, e
        if value in (oo, -oo):
            sizes.append(mpmath.re(at) if value == oo else -mpmath.re(at))
            continue
        want = numeric_value(value, 100)
        assert want is not None, value
        errors.append(mpmath.fabs(at - want))
    if errors:
        assert errors[1] < 1e-20 and errors[1] < errors[0], (e, errors)
    else:
        assert 10 < sizes[0] < sizes[1]/1.5, (e, sizes)


@pytest.mark.parametrize('e, z0, d, value', [
    (log(x), Integer(-1), I, I*pi),
    (log(x), Integer(-1), -I, -I*pi),
    (log(x), Integer(-1), 1 + I, I*pi),
    (log(x), Integer(-1), -1 - I, -I*pi),
    (log(-x), Integer(1), I, -I*pi),
    (sqrt(x), Integer(-4), I, 2*I),
    (sqrt(x), Integer(-4), -I, -2*I),
    (x**Rational(1, 3), Integer(-8), I, 1 + sqrt(3)*I),
    (x**Rational(1, 3), Integer(-8), -I, 1 - sqrt(3)*I),
    (asin(x), Integer(2), I, pi/2 + I*acosh(2)),
    (asin(x), Integer(2), -I, pi/2 - I*acosh(2)),
    (asin(x), Integer(-2), -I, -pi/2 - I*acosh(2)),
    (acos(x), Integer(2), I, -I*acosh(2)),
    (atanh(x), Integer(2), I, atanh(2) + I*pi),
    (acoth(x), Rational(1, 2), I, acoth(Rational(1, 2))),
    (acoth(x), Rational(1, 2), -I, acoth(Rational(1, 2)) + I*pi),
    (atan(x), 2*I, -Integer(1), -pi/2 + I*atanh(Rational(1, 2))),
    (atan(x), 2*I, Integer(1), pi/2 + I*atanh(Rational(1, 2))),
    (acosh(x), Integer(-2), -I, acosh(2) - I*pi),
    (polylog(2, x), Integer(2), I, pi**2/4 + I*pi*log(2)),
    (polylog(2, x), Integer(2), -I, pi**2/4 - I*pi*log(2)),
    (Ei(x), Integer(-1), I, Ei(-1) + I*pi),
    (expint(1, x), Integer(-1), -I, -Ei(1) + I*pi),
    (lambertw(x), Integer(-1), I, LambertW(-1)),
    (lambertw(x), Integer(-1), -I, conjugate(LambertW(-1))),
    (elliptic_k(x), Integer(2), I, conjugate(elliptic_k(2))),
    (loggamma(x), Rational(-1, 2), I, log(2*sqrt(pi)) - I*pi),
    (sqrt_(x**2 - 1), Integer(0), I, I),
    (log(log(x)), Rational(1, 2), -I, log(log(2)) - I*pi),
    (sqrt_(1 - sqrt_(x)), Integer(4), I, -I),
    (sin(x)/x, Integer(0), I, Integer(1)),
    (x*log(x), Integer(0), I, Integer(0)),
    (log(x), Integer(0), I, -oo),
    (1/x**2, Integer(0), I, -oo),
])
def test_complex_directions(e: Expr, z0: Expr, d: Expr, value: Expr) -> None:
    # the limit along z0 + d*t, t -> 0+: on the cut of a function and off it (ValueError before: the direction had
    # to be '+', '-' or '+-')
    found = limit(e, x, z0, d)
    assert not isinstance(found, Limit), (e, z0, d)
    if value in (oo, -oo):
        assert found == value
    else:
        difference = numeric_value(found - value, 200)
        assert difference is not None and mpmath.fabs(difference) < 1e-40, (e, z0, d, found)
    _along(e, z0, d, value)


def test_complex_directions_to_infinities() -> None:
    # gamma(I*t) ~ -I/t, exp(1/x) along 1 + I grows without bound, along -1 - I vanishes, along I turns on a circle
    assert limit(gamma(x), x, 0, I) == -oo*I
    assert limit(gamma(x), x, 0, -I) == oo*I
    assert limit(exp(1/x), x, 0, 1 + I) == zoo
    assert limit(exp(1/x), x, 0, -1 - I) == 0
    assert isinstance(limit(exp(1/x), x, 0, I), Limit)
    assert limit(atan(x), x, I, 1) == oo*I


def test_real_directions_are_sides() -> None:
    assert limit(1/x, x, 0, -1) == -oo
    assert limit(1/x, x, 0, 2) == oo
    assert limit(1/x, x, 0, Integer(1)) == oo
    assert Limit(1/x, x, 0, -3).direction == '-'


def test_complex_direction_node() -> None:
    node = Limit(exp(1/x), x, 0, I)
    assert str(node) == 'Limit(exp(1/x), x, 0, dir=I)'
    assert node.complex_direction == I
    assert node.func(*node.args) == node
    assert node.doit() == node
    with pytest.raises(ValueError):
        limit(1/x, x, oo, I)        # the point is its own direction
    with pytest.raises(ValueError):
        limit(1/x, x, 0, Integer(0))
    with pytest.raises(ValueError):
        limit(1/x, x, 0, Symbol('d'))


def test_complex_directions_with_parameters() -> None:
    # log(x - p) along -I at 0: log(p) - I*pi (log(-p) - 2*I*pi in the form found)
    found = limit(log(x - p), x, 0, -I)
    assert mpmath.fabs(numeric_value((found - log(p) + I*pi).subs(p, Rational(3, 2)), 200)) < 1e-40
    # log(x + a) at 0, a real: from above the principal value, from below the cases of the sign of a
    assert limit(log(x + a), x, 0, I, cases=True).subs(a, -2) == log(-2)
    below = limit(log(x + a), x, 0, -I, cases=True)
    for value, want in ((Integer(-2), log(2) - I*pi), (Rational(1, 3), -log(3))):
        difference = numeric_value(below.subs(a, value) - want, 200)
        assert difference is not None and mpmath.fabs(difference) < 1e-40, (value, below)
    assert below.subs(a, 0) == -oo
