from __future__ import annotations

from sympy import Eq, Function, Piecewise, Symbol, symbols, besselj, bessely, hyper, legendre, log, sqrt, Rational, Basic, S, exp
from sympy.core.expr import Expr

from sympy_extras.solvers.special_sympy import (special_solutions, bessel_solutions, whittaker_solutions,
    hypergeometric_solutions, whittaker_m)
from sympy_extras.solvers.linear_ode_sympy import dsolve_linear

x = Symbol('x')
y = Function('y')(x)
a, b, c, n = symbols('a b c n')
_VALUES: dict[Basic, Basic] = {a: Rational(3, 10), b: Rational(17, 10), c: Rational(23, 10), n: Rational(2, 5)}


def _residual(equation: Expr, solution: Expr) -> float:
    # evaluated natively: SymPy's hermite and jacobi raise at negative
    # numerical indices, which the native functions take
    from sympy_extras.interop import expr_from_sympy
    native = expr_from_sympy(equation.subs(y, solution).doit())
    e = native.subs({expr_from_sympy(k): expr_from_sympy(v) for k, v in _VALUES.items()})
    return max(abs(complex(e.subs(expr_from_sympy(x), expr_from_sympy(v)).evalf(20)))
               for v in (Rational(7, 10), Rational(13, 10), Rational(21, 10)))


def _solved(equation: Expr, count: int = 2) -> list[Expr]:
    found = special_solutions(equation, y)
    assert found is not None, equation
    assert len(found) == count, found
    for s in found:
        assert _residual(equation, s) < 1e-10, (equation, s)
    return found


def test_bessel() -> None:
    found = _solved(y.diff(x, 2) + x*y)                           # Airy
    assert found[0] == sqrt(x)*besselj(Rational(1, 3), 2*x**Rational(3, 2)/3)
    _solved(y.diff(x, 2) + (a*x + b)*y)
    found = _solved(x**2*y.diff(x, 2) + x*y.diff(x) + (x**2 - n**2)*y)
    assert found == [besselj(n, x), bessely(n, x)]
    _solved(x*y.diff(x, 2) + y.diff(x) + a*y)
    _solved(x*y.diff(x, 2) - y.diff(x) + a*y)
    _solved(4*y.diff(x, 2) + 9*x*y)
    _solved(y.diff(x, 2) - x**4*y)
    assert bessel_solutions(x**2 + a, x) is None


def test_whittaker() -> None:
    _solved(y.diff(x, 2) - (x**2 + a)*y)                          # parabolic cylinder
    _solved(y.diff(x, 2) - 2*x*y.diff(x) + a*y)                    # Hermite
    _solved(y.diff(x, 2) + a*y.diff(x) + (-b**2*x**2 - c)*y)
    _solved(x*y.diff(x, 2) + (b - x)*y.diff(x) - a*y)              # Kummer
    _solved(y.diff(x, 2) + x*y.diff(x) + (n + 1)*y)
    # 2 mu integer: M_{k,-mu} is not defined, W_{k,mu} (a Meijer G) is the second solution
    _solved(x*y.diff(x, 2) + (a + x)*y)
    assert whittaker_m(S.Zero, Rational(1, 2), x) == x*exp(-x/2)*hyper((1,), (2,), x)
    assert whittaker_solutions(-x, x) is None


def test_hypergeometric() -> None:
    found = _solved((1 - x**2)*y.diff(x, 2) - 2*x*y.diff(x) + n*(n + 1)*y)   # Legendre
    assert found[0] == legendre(n, x)
    _solved(x*(1 - x)*y.diff(x, 2) + (c - (a + b + 1)*x)*y.diff(x) - a*b*y)             # Gauss
    _solved((1 - x**2)*y.diff(x, 2) - x*y.diff(x) + n**2*y)                             # Chebyshev
    # logarithmic at 0 and 1: the second solution is the one at infinity
    _solved(x*(x - 1)*y.diff(x, 2) + (2*x - 1)*y.diff(x) + a*y)
    # three finite regular singular points with infinity regular
    _solved(4*x**2*(x - 1)**2*(x - 2)**2*y.diff(x, 2) - y)
    # four singular points (Heun) are not hypergeometric
    assert hypergeometric_solutions(1/(x**2*(x - 1)**2*(x - 2)**2) + 1/x, x) is None
    assert special_solutions((x**2 - 1)*(x - 2)*y.diff(x, 2) + y, y) is None


def test_dsolve_linear_uses_special_functions() -> None:
    found = dsolve_linear(x*y.diff(x, 2) + y.diff(x) + a*y, y, special_values=False)
    assert found == [besselj(0, 2*sqrt(a)*sqrt(x)), bessely(0, 2*sqrt(a)*sqrt(x))]
    # at a = 0 the Bessel functions are 1 and bessely(0, 0), infinite: the
    # equation there, x*y'' + y' = 0, has the solutions 1 and log(x)
    found = dsolve_linear(x*y.diff(x, 2) + y.diff(x) + a*y, y)
    assert found == [Piecewise((1, Eq(a, 0)), (besselj(0, 2*sqrt(a)*sqrt(x)), True)),
                     Piecewise((log(x), Eq(a, 0)), (bessely(0, 2*sqrt(a)*sqrt(x)), True))]
    found = dsolve_linear(y.diff(x, 2) + x*y, y)
    assert len(found) == 2 and all(_residual(y.diff(x, 2) + x*y, s) < 1e-10 for s in found)


def test_zero_normal_form_does_not_crash() -> None:
    # sympy-extras#42: with r = 0 the normal form is z'' = 0, which has
    # no singular points at all, and the pole bookkeeping indexed an
    # empty list. None is the acceptable answer, an IndexError is not.
    from sympy import Symbol, Integer, Function, Eq
    from sympy_extras.solvers.special_sympy import bessel_solutions, whittaker_solutions
    from sympy_extras.solvers.first_order_sympy import riccati_ode
    x = Symbol('x')
    assert bessel_solutions(Integer(0), x) is None
    assert whittaker_solutions(Integer(0), x) is None
    y = Function('y')(x)
    riccati_ode(Eq(y.diff(x), y**2), y)        # must not raise
