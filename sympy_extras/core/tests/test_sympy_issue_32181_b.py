"""sympy/sympy#32181, group B: the series of an expression with a
``Piecewise`` (item PI2).

The series of ``Piecewise._eval_nseries`` was the ``Piecewise`` of the
series of the branches, one term for the series of a product, a power or
a function, which kept its leading term only. The expected values are
those of the branch which holds next to the point, checked with mpmath
at 50 digits: the remainder divided by ``h**n`` stays bounded for ``h``
from ``1e-3`` to ``1e-5``.
"""
from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.logic import false, true
from sympy_extras.core.order import O
from sympy_extras.core.relational import eq, gt, lt
from sympy_extras.functions import cos, exp, log, piecewise, sin
from sympy_extras.functions.elementary._piecewise_germs import condition_near_zero, piecewise_germ
from sympy_extras.functions.elementary.piecewise import Piecewise

x, y = Symbol('x', real=True), Symbol('y', real=True)
p = piecewise((exp(x), lt(x, 1)), (cos(x), true))


def test_PI2_products_powers_and_functions_of_a_piecewise() -> None:
    # sympy/sympy#32181 PI2: x + O(x**3), 1 + x + O(x**3), 1/x + O(x**2), O(x**3), 2 + O(x**2) and
    # x + O(x**3) before: the Piecewise of the series was one term, of which the leading one was kept
    assert (p*sin(x)).series(x, 0, 3) == x + x**2 + O(x**3)
    assert (p*(1 + x)).series(x, 0, 3) == 1 + 2*x + 3*x**2/2 + O(x**3)
    assert (p/x).series(x, 0, 2) == 1/x + 1 + x/2 + O(x**2)
    assert log(p).series(x, 0, 3) == log(exp(x)).series(x, 0, 3)
    assert (Integer(2)**p).series(x, 0, 2) == (Integer(2)**exp(x)).series(x, 0, 2)
    assert (p.diff(x)*x).series(x, 0, 3) == x + x**2 + O(x**3)
    assert (p*sin(x)).nseries(x, 0, 3) == x + x**2 + O(x**3)


def test_PI2_other_points_and_directions() -> None:
    # sympy/sympy#32181 PI2: at -3 the branch cos(x) holds, and the coefficient of (x + 3) was cos(3)**2,
    # that of exp(x)*sin(x) of the leading term only
    q = piecewise((cos(x), lt(x, -1)), (exp(x), true))
    assert (q*sin(x)).series(x, -3, 2) == (cos(x)*sin(x)).series(x, -3, 2)
    assert (p*sin(x)).series(x, 1, 2) == (cos(x)*sin(x)).series(x, 1, 2)
    assert (p*sin(x)).series(x, 1, 2, dir='-') == (exp(x)*sin(x)).series(x, 1, 2, dir='-')
    assert (p*sin(x)).series(x, 0, 3, dir='-') == x + x**2 + O(x**3)
    a = piecewise((x, gt(x, 0)), (-x, true))*exp(x)
    assert a.series(x, 0, 3) == x + x**2 + O(x**3)
    assert a.series(x, 0, 3, dir='-') == -x - x**2 + O(x**3)


def test_PI2_branches_which_depend_on_the_parameters() -> None:
    # sympy/sympy#32181 PI2: x + O(x**3) whatever y before, right for y >= 1 only
    assert (piecewise((exp(x), lt(y, 1)), (cos(x), true))*sin(x)).series(x, 0, 3) == \
        piecewise((x + x**2 + O(x**3), lt(y, 1)), (x + O(x**3), true))
    # the branch exp(x) holds next to 0 for y > 0 (at y = 0 the condition x < 0 fails)
    expected = piecewise((x + x**2 + O(x**3), gt(y, 0)), (x + O(x**3), true))
    q = piecewise((exp(x), lt(x, y)), (cos(x), true))*sin(x)
    assert q.series(x, 0, 3) == expected
    assert q.nseries(x, 0, 3) == expected
    for value, series in ((Rational(1, 2), x + x**2), (Integer(0), x), (Integer(-2), x)):
        assert q.subs(y, value).series(x, 0, 3) == series + O(x**3)


def test_PI2_condition_near_zero() -> None:
    assert condition_near_zero(lt(x, y), x) == gt(y, 0)
    assert condition_near_zero(lt(x, 1), x) is true
    assert condition_near_zero(lt(x*log(x), 0), x) is true
    assert condition_near_zero(gt(sin(x), y), x) == (y <= 0)
    assert condition_near_zero(lt(1/x, 1), x) is false
    # undecided: the sign of the leading term x*y depends on y and vanishes at y = 0
    assert condition_near_zero(lt(x*y, 0), x) is None
    # Eq(x*y, 0) holds next to 0 at y = 0 only
    assert condition_near_zero(eq(x*y, 0), x) is None
    assert condition_near_zero(eq(x, 0), x) is false
    assert isinstance(p, Piecewise) and piecewise_germ(p, x) == exp(x)
