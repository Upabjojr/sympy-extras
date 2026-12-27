"""Regression tests of the open bugs of group A (wrong results, Order, limits and series)."""
from sympy_extras.core import Integer, O, Symbol, oo, order, sqrt
from sympy_extras.core.expr import Expr
from sympy_extras.core.order import Order


def _o(e: Expr, n: Symbol) -> Order:
    o = O(e, (n, oo))
    assert isinstance(o, Order)
    return o


def test_order_contains_of_a_function_which_jumps_sympy_31933() -> None:
    # O(1, (n, oo)).contains(1/(1 + floor(sqrt(n)) - sqrt(n))) raised NotImplementedError (the mrv of an
    # AccumBounds in Gruntz's algorithm); catching every NotImplementedError of the limit would break
    # test_exponentials_of_one_class_with_symbolic_ratio, so only functions which jump are undecided
    from sympy_extras.functions import floor
    n = Symbol('n')
    e = 1/(1 + floor(sqrt(n)) - sqrt(n))
    # 1 + floor(sqrt(n)) - sqrt(n) is in (0, 1]: e is not bounded (n = k**2 - 1), it is not O(1); undecided
    assert _o(Integer(1), n).contains(e) is None
    assert _o(sqrt(n), n).contains(e) is None
    assert order(e, (n, oo)) == O(e, (n, oo))
    # order(floor(sqrt(n)) - sqrt(n), (n, oo)) raised ValueError (accumulation bounds with symbolic ends)
    o = order(floor(sqrt(n)) - sqrt(n), (n, oo))
    assert o.has(floor(sqrt(n)))
    # bounded between 1/2 and 1: decided as before
    assert _o(Integer(1), n).contains(1/(2 + floor(sqrt(n)) - sqrt(n))) is True
    assert _o(sqrt(n), n).contains(floor(sqrt(n))) is True


def test_limit_of_the_modulus_of_complex_geometric_terms_sympy_31871() -> None:
    # Gruntz's algorithm raised NotImplementedError("Result depends on the sign of sign(log(3) + I*pi/2)"):
    # the expression goes like (2/b)**x
    import mpmath
    from sympy_extras.core import I, Rational
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import abs_
    for x in (Symbol('x'), Symbol('x', real=True)):
        assert limit(abs_((1 + (-2)**x)/(1 + (3*I)**x)), x, oo) == 0
        assert limit(abs_((1 + (-2)**x)/(1 + (2*I)**x)), x, oo) == 1
        assert limit(abs_((1 + (-2)**x)/(1 + (Rational(3, 2)*I)**x)), x, oo) == oo
    x = Symbol('x')
    assert limit(abs_(x*(-2)**x + 3**x)/3**x, x, oo) == 1
    assert limit(x**5*abs_((1 + (-2)**x)/(1 + (3*I)**x)), x, oo) == 0
    # numerically
    for b, want in ((3, 0.0), (2, 1.0)):
        value = abs((1 + mpmath.power(-2, 200.5))/(1 + mpmath.power(b*1j, 200.5)))
        assert abs(value - want) < 1e-6


def test_limit_of_a_function_of_several_moving_arguments_sympy_30641() -> None:
    # NotImplementedError("MRV set computation for functions in several variables not implemented.")
    import mpmath
    from sympy_extras.core import pi
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import erf2, exp, gamma, lowergamma, uppergamma
    x = Symbol('x')
    assert limit(exp(x)*erf2(exp(-x), 2*exp(-x)), x, oo) == 2/sqrt(pi)
    assert limit(x*erf2(1/x, 3/x), x, oo) == 4/sqrt(pi)
    assert limit(x*erf2(exp(-x), 1/x), x, oo) == 2/sqrt(pi)
    # not by the maximum of the mrv sets of the arguments, whose series gave 0 and 1 here
    assert limit(lowergamma(x, x)/gamma(x), x, oo) == 1/Integer(2)
    assert limit(uppergamma(x, x)/gamma(x), x, oo) == 1/Integer(2)
    v = mpmath.mpf(40)
    assert abs(mpmath.exp(v)*(mpmath.erf(2*mpmath.exp(-v)) - mpmath.erf(mpmath.exp(-v))) - 2/mpmath.sqrt(mpmath.pi)) < 1e-10
    assert abs(mpmath.gammainc(10**6, 0, 10**6, regularized=True) - 0.5) < 1e-3


def test_series_of_subs_with_the_variable_in_the_point_sympy_21394() -> None:
    # Subs(Derivative(f(x, y, z), x), y, g(x, z)).series(z, 0, 2) returned the Subs itself
    from sympy_extras.core import Derivative, Function, Subs
    from sympy_extras.core.function import AppliedUndef
    from sympy_extras.functions import exp, sin
    f, g = Function('f'), Function('g')
    x, y, z = Symbol('x'), Symbol('y'), Symbol('z')
    e = Subs(Derivative(f(x, y, z), x), y, g(x, z))
    s = e.series(z, 0, 2)
    assert s.getO() == order(z**2, z)
    assert s.removeO() == e.taylor_term(0, z) + e.taylor_term(1, z)
    # with concrete functions, against the series of the substituted expression
    def concrete(t: Expr) -> Expr:
        from sympy_extras.core.expr import as_expr
        u = t.replace(lambda n: isinstance(n, AppliedUndef) and n.func == f,
                               lambda n: sin(n.args[0]*n.args[1] + n.args[2]**2 + n.args[2]*n.args[0]))
        u = as_expr(u).replace(lambda n: isinstance(n, AppliedUndef) and n.func == g,
                               lambda n: n.args[0]*n.args[1] + exp(n.args[1]))
        return as_expr(u).doit()
    want = concrete(e).series(z, 0, 3).removeO()
    got = concrete(e.series(z, 0, 3).removeO())
    assert (want - got).expand().simplify() == 0
    # the point shifted by z
    s2 = f(x, y, z).diff(x).subs(x, x + z).series(z, 0, 2)
    assert s2.getO() == order(z**2, z) and s2.removeO().has(z)


def test_limit_with_symbolic_powers_of_rational_functions_sympy_5172() -> None:
    # the c > 1 case of sympy/sympy#5172: the powers (w**k*r)**c with a symbolic c were not split, and the
    # leading term was not found ("has no leading term", then "Not sure of sign of q - 4")
    from sympy_extras.core import Rational, zoo, nan
    from sympy_extras.core.limits import limit
    n = Symbol('n')
    q = Symbol('q', positive=True)
    r = Symbol('r', positive=True)
    c = 1 + q

    def E(c: Expr, r: Expr) -> Expr:
        return ((2*n*(n - r + 1)/(n + r*(n - r + 1)))**c + (r - 1)*(n*(n - r + 2)/(n + r*(n - r + 1)))**c
                - n)/(n**c - n)
    from sympy_extras.core.evalf import numeric_value
    value = limit(E(c, r), n, oo)
    for qv, rv in ((Rational(3, 2), Rational(7, 3)), (Rational(1, 5), Integer(9))):
        difference = numeric_value((value - (2**c + r - 1)/(r + 1)**c).subs({q: qv, r: rv}), 100)
        assert difference is not None and abs(complex(difference)) < 1e-25
    assert limit(E(c, Integer(2)), n, oo) == (Rational(2, 3))**c + 3**(-c)
    assert limit(E(1 - q, r), n, oo) == 1
    # zoo times a function which cancels to 0 is nan (the case c = 1, a quotient 0/0)
    assert limit(zoo*(n**2/(3*n - 2) + 2*n*(n - 1)/(3*n - 2) - n), n, oo) is nan
