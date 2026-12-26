"""The RootSum node and root_sum on the core, and the domain EX."""
from __future__ import annotations

import mpmath

from sympy_extras.core import I, Lambda, Rational, sqrt
from sympy_extras.core.symbol import Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import log
from sympy_extras.polys.cad.indexedroot import IndexedRoot
from sympy_extras.polys.domains.expressiondomain import EX
from sympy_extras.polys.rootoftools import RootSum, root_sum

t, x, a = Symbol('t'), Symbol('x'), Symbol('a')


def test_unevaluated_node() -> None:
    r = RootSum(t**2 - 1, Lambda(t, t**2), t)
    # the constructor does not evaluate; doit writes the roots
    assert isinstance(r, RootSum) and r.args == (t**2 - 1, Lambda(t, t**2), t)
    assert r.doit() == 2
    assert r.free_symbols == set() and r.bound_symbols == (t,)


def test_evaluation() -> None:
    L = Lambda(t, t*log(x + t))
    assert root_sum(t - 2, L, t) == 2*log(x + 2)
    assert root_sum(t**3 - 1, L, t, quadratic=True) == log(x + 1) + \
        (-Rational(1, 2) - sqrt(3)*I/2)*log(x - Rational(1, 2) - sqrt(3)*I/2) + \
        (-Rational(1, 2) + sqrt(3)*I/2)*log(x - Rational(1, 2) + sqrt(3)*I/2)
    # the quadratic factor stays without quadratic=True
    r = root_sum(4*t**3 - 2*t - 2, L, t)
    assert r == log(x + 1) + RootSum(2*t**2 + 2*t + 1, L, t)
    # constants taken out
    assert root_sum(t**3 - t - 1, Lambda(t, 2*t*log(x + t) + 3), t) == \
        2*RootSum(t**3 - t - 1, L, t) + 9
    # a function free of the variable: the degree times it
    assert root_sum(t**3 - t - 1, Lambda(t, x), t) == 3*x
    # a rational function: the trace (sum of the roots, of their squares,
    # of 1/(x + r))
    assert root_sum(t**3 - t - 1, Lambda(t, t), t) == 0
    assert root_sum(t**3 - t - 1, Lambda(t, t**2), t) == 2
    assert root_sum(t**3 - t - 1, Lambda(t, 1/(x + t)), t) == (3*x**2 - 1)/(x**3 - x + 1)
    # parameters: the roots scaled (preprocess_roots)
    assert root_sum(t**2 + 1/(4*a**2), L, t, quadratic=True) == (-I*log(x - I/(2*a))/2 + I*log(x + I/(2*a))/2)/a


def test_derivative() -> None:
    r = root_sum(t**3 - t - 1, Lambda(t, t*log(x + t)), t)
    # SymPy's form, factored
    assert str(r.diff(x)) == '-(2*x - 3)/(x**3 - x + 1)'
    # SymPy 1.14 gives 1/x: RootSum.new returns a function free of the
    # variable without the degree
    assert RootSum(t**3 - t - 1, Lambda(t, log(t*x)), t).diff(x) == 3/x


def test_substitution_and_numerical_value() -> None:
    r = RootSum(t**3 + t + 1, Lambda(t, t*log(x - t)), t)
    s = r.subs(x, 2)
    assert isinstance(s, RootSum) and s.free_symbols == set()
    # the bound variable is left alone
    assert r.subs(t, 5) == r
    value = numeric_value(s, 80)
    explicit = numeric_value(s.doit(), 80)
    assert value is not None and explicit is not None and abs(value - explicit) < 1e-20


def test_interop_round_trip() -> None:
    import sympy
    from sympy_extras.interop import from_sympy, to_sympy
    T, X = sympy.symbols('t x')
    s = sympy.RootSum(T**3 - T - 1, sympy.Lambda(T, T*sympy.log(X + T)))
    native = from_sympy(s)
    assert isinstance(native, RootSum)
    assert to_sympy(native) == s
    X_ = from_sympy(X)
    assert isinstance(X_, Symbol)
    assert to_sympy(native.diff(X_)) == s.diff(X)


def test_expression_domain() -> None:
    # SymPy's EX: cancel, then expand over the products
    assert EX.add(1/a, a) == a + 1/a
    assert EX.exquo(a**2 - 1, a + 1) == a - 1
    assert EX.is_zero(EX.sub(sqrt(2)*sqrt(3), sqrt(6)))
    assert EX.gcd(2*a, 4*a) == 1
    assert EX.is_negative(-a) and not EX.is_negative(a)


def test_function_with_a_linear_denominator() -> None:
    # the derivative of a sum of logarithms log(x - t) over the roots: 97 s with sqrt(2) in the coefficients
    q = t**3 + sqrt(2)*t + 1
    f = RootSum(q, Lambda(t, log(x - t)/(3*t**2 + sqrt(2))), t).diff(x)
    assert (f*(x**3 + sqrt(2)*x + 1)).simplify() == 1
    # against the sums over the numerical roots
    roots = mpmath.polyroots([1, 0, mpmath.sqrt(2), 1], maxsteps=100, extraprec=100)
    for g, exact in ((t**4/(2*x - 3*t), lambda r: r**4/(mpmath.mpf(10)/7 - 3*r)),
                     ((t + 1)/((t**2 + 5)*(1 + x*t)), lambda r: (r + 1)/((r**2 + 5)*(1 + mpmath.mpf(5)/7*r))),
                     (1/((x - t)*(x + t)), lambda r: 1/(mpmath.mpf(25)/49 - r**2))):
        value = numeric_value(root_sum(q, Lambda(t, g), t).subs(x, Rational(5, 7)), 53)
        assert value is not None and abs(complex(value) - complex(sum(exact(r) for r in roots))) < 1e-10, g


def test_substitution_does_not_capture_the_bound_variables() -> None:
    # RootSum(x**3 + x + 3, Lambda(x, x*y), x).subs(y, x) was -2, the sum of the squares of the roots
    # (sympy/sympy#31279, F7): the sum of the roots times the free x is 0
    f, x, y = t**3 + 2*t**2 + t + 3, Symbol('x'), Symbol('y')
    s = RootSum(f, Lambda(t, t*y), t)
    assert s.subs(y, t) == s.subs(y, x).subs(x, t) == -2*t
    # the variable of the function, other than the one of the polynomial
    assert RootSum(f, Lambda(x, x*y), t).subs(y, x) == -2*x
    # a coefficient of the polynomial
    p = RootSum(t**3 + y*t**2 + 1, Lambda(t, log(1 + t**2)), t)
    q = p.subs(y, t)
    assert q.free_symbols == {t}
    left, right = numeric_value(q.subs(t, 2), 53), numeric_value(p.subs(y, 2), 53)
    assert left is not None and right is not None and abs(left - right) < 1e-12
    # the bound variable itself is left alone
    assert p.subs(t, 5) == p


def test_indexed_root_substitution_does_not_capture_its_variable() -> None:
    x, y = Symbol('x'), Symbol('y')
    r = IndexedRoot(y**3 + x*y - 1, y, 0).subs(x, y)
    assert r.free_symbols == {y}
    assert r.subs(y, 1) == IndexedRoot(y**3 + x*y - 1, y, 0).subs(x, 1)


def test_derivative_with_moving_roots() -> None:
    # sympy/sympy#31179: the roots of a polynomial depending on x move with it; the derivative was 0 for
    # RootSum(t**3 + x*t + 1, t**4) = 2*x**2 (Newton's identities), and ignored r'(x) in general
    from sympy_extras.core import Derivative, Integer
    x, t = Symbol('x'), Symbol('t')
    assert RootSum(t**3 + x*t + 1, Lambda(t, t**4), t).diff(x) == 4*x
    # sum of log(r): sum r'/r = -sum 1/P'(r) = 0
    assert RootSum(t**3 + x*t + 1, Lambda(t, log(t)), t).diff(x) == 0
    r = RootSum(t**3 + x*t + 1, Lambda(t, log(x - t)), t)
    d = r.diff(x)
    for value in (Rational(1, 3), Integer(2), Rational(-7, 5)):
        h = Rational(1, 10**12)
        above, below = numeric_value(r.subs(x, value + h), 200), numeric_value(r.subs(x, value - h), 200)
        dv = numeric_value(d.subs(x, value), 200)
        assert above is not None and below is not None and dv is not None
        with mpmath.workprec(200):
            assert abs((above - below)*h.q/2 - dv) < 1e-15
    # a polynomial with a double root for every x: no formula, the derivative unevaluated
    assert isinstance(RootSum((t**2 + x)**2, Lambda(t, t**4), t).diff(x), Derivative)
    # free of x: the factor of the degree is kept (the first part of the issue)
    assert RootSum(t**3 + t + 1, Lambda(t, log(t*x)), t).diff(x) == 3/x
