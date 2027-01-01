"""Known bugs, batch 39 (group B): ``eq`` with ``nan``, the arguments of
``Derivative`` and ``Subs`` built at every call."""
from sympy_extras.core import Function, Integer, Symbol, eq, ne, oo, zoo
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import Derivative, Lambda, Subs
from sympy_extras.core.logic import false, true
from sympy_extras.core.numbers import nan
from sympy_extras.core.relational import Eq, Ne

x, y = Symbol('x'), Symbol('y')
r = Symbol('r', real=True)
f = Function('f')


def test_nan_equals_nothing() -> None:
    # eq(nan, nan) was true (the structural test a == b came before the nan
    # rule) and eq(x, nan) stayed unevaluated; SymPy's Eq(nan, nan) and
    # Eq(x, nan) are False: nan is equal to nothing, not even to nan
    assert eq(nan, nan) is false and ne(nan, nan) is true
    for other in (x, r, Integer(1), oo, zoo, x + 1):
        assert eq(nan, other) is false and eq(other, nan) is false
        assert ne(nan, other) is true and ne(other, nan) is true
    # the nodes stay equal as objects, and the unevaluated relation stays
    assert nan == nan and hash(nan) == hash(nan)
    assert Eq(nan, nan).lhs == nan and Eq(nan, nan).doit() is false
    assert Ne(x, nan).subs(x, nan) is true
    # (the other infinities are still equal to themselves)
    assert eq(oo, oo) is true and eq(zoo, zoo) is true


def test_unchanged_derivative_is_not_evaluated_by_a_substitution() -> None:
    # Derivative.args built new pairs at every call, so that an xreplace which
    # changed nothing rebuilt the derivative, and _xreplace_evaluated
    # differentiated it: Derivative(x**2, x)._xreplace_evaluated({}) was 2*x
    d = Derivative(x**2, x)
    assert d._xreplace_evaluated({}) is d and d.xreplace({y: 1}) is d
    assert d.args is d.args
    assert d._xreplace_evaluated({y: Integer(1)}) is d
    assert (d + y)._xreplace_evaluated({y: Integer(1)}) == Derivative(x**2, x) + 1
    # (a change inside still evaluates it, as before)
    assert Derivative(x**2*y, x)._xreplace_evaluated({y: Integer(3)}) == 6*x
    # the same for Subs: Subs(x**2, x, 2)._xreplace_evaluated({}) was 4
    s = Subs(x**2, x, 2)
    assert s._xreplace_evaluated({}) is s and s.xreplace({y: 1}) is s
    assert s.args is s.args
    assert Subs(x**2 + y, x, 2)._xreplace_evaluated({y: Integer(1)}) == 5
    # a node whose arguments are still built at every call is kept as well
    lam = Lambda(x, x**2)
    assert lam.xreplace({y: 1}) is lam and lam._xreplace_evaluated({}) is lam
    # the derivative of an undefined function keeps working
    g = f(2*x).diff(x)
    assert g.subs(x, y) == f(2*y).diff(y)
    assert g._xreplace_evaluated({}) is g


def test_struve_tail_at_an_argument_going_to_the_variable_of_gruntz() -> None:
    # inside gruntz the argument x - exp(-x) is X - w, X standing for -log(w):
    # the helper struvel(nu, z) - besseli(nu, z) was written out there, its
    # series in w had struvel(0, X), besseli(1, X), ... (of the class of w) in
    # its coefficients, and the limit stayed unevaluated; the helper now stays,
    # its derivatives helpers again (checked with mpmath: x**2*exp(x)*(f(x -
    # exp(-x)) - f(x)) is -0.63782 at x = 40 and -0.63692 at x = 80)
    from sympy_extras.core import Rational, pi
    from sympy_extras.functions import exp
    from sympy_extras.core.limits import limit
    from sympy_extras.functions.special.bessel import besseli, bessely
    from sympy_extras.functions.special.struve import struveh, struvel
    d = exp(-x)

    def modified(nu: Rational, z: Expr) -> Expr:
        return struvel(nu, z) - besseli(nu, z)

    def ordinary(nu: Rational, z: Expr) -> Expr:
        return struveh(nu, z) - bessely(nu, z)

    assert limit(x**2*exp(x)*(modified(Integer(0), x - d) - modified(Integer(0), x)), x, oo) == -2/pi
    # (0.21231 at x = 80; -0.21211 at x = 80 for H)
    assert limit(exp(x)*(modified(Integer(2), x - d) - modified(Integer(2), x)), x, oo) == 2/(3*pi)
    assert limit(exp(x)*(ordinary(Integer(2), x - d) - ordinary(Integer(2), x)), x, oo) == -2/(3*pi)
    # (a fractional order: -0.52905 at x = 80, the limit -0.528942...)
    found = limit(x**Rational(5, 3)*exp(x)*(modified(Rational(1, 3), x - d) - modified(Rational(1, 3), x)), x, oo)
    value = found.evalf(20)
    assert abs(complex(value) + 0.528942493) < 1e-8


def test_gruntz_zero_test_of_a_coefficient_with_a_derivative() -> None:
    # the numerical zero test of a leading coefficient gave its parameters
    # values by xreplace, also the variable of a derivative (a helper written
    # out in a series: Derivative(lerchphi(1, p, 3), p)), and raised
    # TypeError; the limit of (zeta(x + exp(-x)) - 1 - 2**-(x + exp(-x)) -
    # 3**-(x + exp(-x)) + 5**-x)*5**x at oo ended so; now undecided
    from sympy_extras.core import Dummy
    from sympy_extras.core.gruntz import _vanishes
    from sympy_extras.functions.special.zeta_functions import lerchphi
    t, p = Symbol('t', positive=True), Dummy('p', positive=True)
    assert _vanishes(Derivative(lerchphi(1, p, 3), p)*t + 1, t) is None
    assert _vanishes(Derivative(f(p), p) - Derivative(f(p), p), t) is True
