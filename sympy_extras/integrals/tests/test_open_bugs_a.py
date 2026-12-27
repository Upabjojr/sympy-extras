"""Regression tests of the open bugs of group A on integrals."""
from sympy_extras.core import I, Integer, Rational, Symbol, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr


def _vanishes(e: Expr, x: Symbol, points: list[Expr]) -> bool:
    for p in points:
        v = numeric_value(e.subs(x, p), 80)
        if v is None or abs(complex(v)) > 1e-15:
            return False
    return True


def test_case_a_equal_to_zero_right_for_complex_x_sympy_30236() -> None:
    # the case a = 0 of the antiderivative of 1/(x*sqrt(x**2 - a**2)) was -sign(x)/x (Trager's sign(d)
    # for sqrt(d**2)), right for real x only
    from sympy_extras.functions import Piecewise
    from sympy_extras.integrals.indefinite import indefinite_integral
    from sympy_extras.integrals.trager import trager_antiderivative
    from sympy_extras.functions import Sign
    x, a = Symbol('x'), Symbol('a')
    points = [Integer(3), Integer(-3), Rational(-1, 2), 2 + I/10, -1 + I, -2 - 3*I, 5*I, -I/3]
    F = trager_antiderivative(1/(x*sqrt(x**2)), x)
    assert F is not None and not F.has(Sign)
    assert _vanishes(F.diff(x) - 1/(x*sqrt(x**2)), x, points)
    G = indefinite_integral(1/(x*sqrt(x**2 - a**2)), x)
    assert isinstance(G, Piecewise) and not G.has(Sign)
    at_zero = G.args[-1].args[0]
    assert isinstance(at_zero, Expr)
    assert _vanishes(at_zero.diff(x) - 1/(x*sqrt(x**2)), x, points)
    # the generic case, with a = 2 and a = -2
    generic = G.args[0].args[0]
    assert isinstance(generic, Expr)
    for value in (Integer(2), Integer(-2)):
        assert _vanishes((generic.diff(x) - 1/(x*sqrt(x**2 - a**2))).subs(a, value), x, points[:6])


def test_meijerint_indefinite_right_for_complex_x() -> None:
    # open bugs, group A, item 5: the native meijerint_indefinite returned SymPy's lowergamma(2/3, x**6)
    # form for erf(x**3) and Piecewise((acosh(x - I), ...), (-I*asin(x - I), True)) for
    # 1/sqrt((x - I)**2 - 1), wrong at complex points, and the branch with log(1/x) for |x| > 1 of the
    # antiderivatives of x**(1/4)*log(x), log(x)/x**2, x*log(x), wrong at x = -3 (log(1/x) is
    # continuous from below on the negative axis, the principal powers from above)
    from sympy_extras.functions import erf, log
    from sympy_extras.integrals.meijerint import meijerint_indefinite
    x = Symbol('x')
    points = [Integer(3), Rational(1, 3), Integer(-3), Rational(-1, 2), 2 + I/10, -1 + I, -2 - 3*I, 5*I, -I/3]
    # the first two were refused; they are now rewritten (task MH): x**4*(x**6)**(-2/3)*lowergamma(2/3, x**6),
    # entire, and log(x - I + sqrt((x - I)**2 - 1)), right wherever the radical of the integrand is analytic
    # (-1 + I is a branch point, where the integrand is infinite)
    for g, where in ((erf(x**3), points), (1/sqrt((x - I)**2 - 1), [p for p in points if p != -1 + I])):
        found = meijerint_indefinite(g, x)
        assert found is not None
        assert _vanishes(found[0].diff(x) - g, x, where)
    for f in (x**Rational(1, 4)*log(x), log(x)/x**2, x*log(x), sqrt(x)*log(x)**2):
        found = meijerint_indefinite(f, x)
        assert found is not None
        assert not found[0].has(log(1/x))
        assert _vanishes(found[0].diff(x) - f, x, points)
