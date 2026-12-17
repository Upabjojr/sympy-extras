"""Functions at a singular point of their own: the nodes ``yn(1, 0)``,
``hankel1(1, 0)``, ``dirichlet_eta(2, 0)``, ``Li(1)`` had no value and
counted as finite constants, which gave wrong limits. The limits are
compared with numeric values next to the point."""
import pytest

from sympy_extras.core import Expr, Integer, Rational, Symbol, oo, zoo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.function import expand_func
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.numbers import I, pi
from sympy_extras.functions import (Li, besselk, bessely, dirichlet_eta, hankel1, hankel2, hn1, hn2, jn, lerchphi,
                                    log, sin, sqrt, yn)

x, s = Symbol('x'), Symbol('s')
HALF = Rational(1, 2)


def _checked(e: Expr, tolerance: float = 1e-4) -> Expr:
    """The limit at 0 from the right, close to the value at 1e-10."""
    found = limit(e, x, 0)
    near, value = numeric_value(e.subs(x, Rational(1, 10**10)), 120), numeric_value(found, 60)
    assert near is not None and value is not None and abs(near - value) < tolerance, (e, found)
    return found


def test_limits_of_spherical_bessel_functions_at_zero() -> None:
    # 0, yn(1, 0) + oo, 0, 0, 0
    assert _checked(x*yn(1, sqrt(x))) == Integer(-1)
    assert _checked(yn(1, sqrt(x)) + 1/x) == Rational(-1, 2)
    assert _checked(sqrt(x)*yn(0, sqrt(x))) == Integer(-1)
    assert _checked(x*hn1(1, sqrt(x))) == -I
    assert _checked(x*hn2(1, sqrt(x))) == I
    assert _checked(x*yn(1, sin(sqrt(x)))) == Integer(-1)
    # 0 (by the limit of yn(1/2, x), the node yn(1/2, 0)), is -0.797884...
    assert _checked(x**Rational(3, 2)*yn(HALF, x)) == -sqrt(Integer(2))/sqrt(pi)
    _checked(x**Rational(4, 3)*yn(Rational(1, 3), x))
    # NotImplementedError
    assert _checked(x**2*yn(1, x)) == Integer(-1)
    assert _checked(x*yn(0, x)) == Integer(-1)
    assert _checked(x*hn2(0, x)) == I
    assert _checked(yn(-2, x)/x) == Rational(-1, 3)
    assert _checked(x**2*jn(-2, x)) == Integer(-1)
    assert _checked(jn(1, x)/x) == Rational(1, 3)


def test_limits_of_hankel_and_bessel_functions_at_zero() -> None:
    # 0
    assert _checked(sqrt(x)*hankel1(1, sqrt(x))) == -2*I/pi
    assert _checked(sqrt(x)*hankel2(1, sqrt(x))) == 2*I/pi
    _checked(sqrt(x)*hankel1(HALF, x))
    _checked(x**Rational(1, 3)*hankel2(Rational(1, 3), x))
    # -oo: the leading term of a negative order which is not an integer was the one of log(x/2)*besselj(nu, x)
    assert _checked(bessely(-HALF, x)/sqrt(x)) == sqrt(Integer(2))/sqrt(pi)
    _checked(x**Rational(1, 3)*bessely(Rational(-1, 3), x))
    # (these were right)
    assert _checked(sqrt(x)*bessely(1, sqrt(x))) == -2/pi
    assert _checked(x*besselk(2, sqrt(x))) == Integer(2)


def test_limits_of_eta_lerchphi_and_li_at_their_singular_points() -> None:
    assert _checked(x**2*dirichlet_eta(2, x)) == Integer(1)
    assert _checked(x**2*dirichlet_eta(2, x - 2)) == Integer(1)
    assert _checked(x*lerchphi(HALF, 1, x)) == Integer(1)
    assert _checked(x*lerchphi(HALF, 1, x - 1)) == HALF
    _checked(lerchphi(HALF, 1, sqrt(x)) - 1/sqrt(x))
    _checked(Li(1 - x) - log(x))
    assert limit(Li(1 + x), x, 0) == -oo


def test_values_at_the_singular_points() -> None:
    for e in (yn(1, 0), yn(HALF, 0), hankel1(0, 0), hankel2(-2, 0), hn1(1, 0), hn2(-1, 0), jn(-HALF, 0),
              dirichlet_eta(2, -1), lerchphi(HALF, 1, 0)):
        assert e == zoo
    assert Li(1) == -oo
    # finite there, as the values next to the point show
    for f, value in ((lambda z: yn(-1, z), 1), (lambda z: yn(-3, z), 0), (lambda z: jn(Rational(-3, 2), z), 0),
                     (lambda z: jn(HALF, z), 0), (lambda z: bessely(-HALF, z), 0)):
        near = numeric_value(f(Rational(1, 10**12)), 60)
        assert f(Integer(0)) == Integer(value) and near is not None and abs(near - value) < 1e-5


def test_a_symbolic_order_gives_no_limit() -> None:
    # 0 for every s; x*jn(-5/4, x) is unbounded, x*dirichlet_eta(2, x) too
    for e in (x*bessely(s, x), x*yn(s, x), x*jn(s, x), x*dirichlet_eta(s, x), x*lerchphi(HALF, s, x)):
        try:
            found = limit(e, x, 0)
        except NotImplementedError:
            continue
        assert isinstance(found, Limit), (e, found)


@pytest.mark.parametrize('e', [yn(1, x), yn(-2, x), jn(2, x), hn1(1, x), hankel1(1, x), bessely(Rational(1, 3), x),
                               lerchphi(HALF, 2, x), Li(1 + x)])
def test_series_at_the_singular_points(e: Expr) -> None:
    # generic Taylor expansions with the node at the point, or an error
    point = Rational(1, 1000)
    series = numeric_value(e.series(x, 0, 4).removeO().subs(x, point), 60)
    value = numeric_value(e.subs(x, point), 60)
    assert series is not None and value is not None and abs(series - value) < 1e-8


def test_series_of_eta_at_a_singular_point() -> None:
    found = dirichlet_eta(2, x - 1).series(x, 0, 1).removeO()
    error = numeric_value((dirichlet_eta(2, x - 1) - found).subs(x, Rational(1, 10**6)), 120)
    assert error is not None and abs(error) < 1e-5 and found.coeff(x, -2) == Integer(-1)


def test_spherical_bessel_functions_of_a_negative_argument() -> None:
    # the factor sqrt(pi/(2*z)) gave the other sign on the negative axis
    for f in (jn, yn, hn1, hn2):
        for n in (-2, -1, 0, 1, 2, 3):
            for z in (Integer(-1), Rational(-7, 2), Integer(2), -1 + I, -1 - I):
                node = f(n, z)
                value, by_waves = numeric_value(node, 60), numeric_value(expand_func(node), 60)
                assert value is not None and by_waves is not None and abs(value - by_waves) < 1e-12, node
                for target in ('besselj', 'bessely'):
                    rewritten = node.rewrite(target)
                    by_bessel = numeric_value(rewritten, 60)
                    assert rewritten != node and by_bessel is not None and abs(value - by_bessel) < 1e-12, node
    value = numeric_value(jn(1, -1), 60)
    assert value is not None and abs(value + 0.30116867893975674) < 1e-12
