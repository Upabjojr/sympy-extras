"""Regression tests of the second pass over the reports against SymPy
(sympy/sympy#31275, #31017) in the special functions: the reflection of
the orthogonal polynomials and the leading term of ``hyper`` in its
parameters, each checked against mpmath."""
from __future__ import annotations

from typing import Callable

import mpmath

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.limits import limit
from sympy_extras.functions import chebyshevt, chebyshevu, gegenbauer, hermite, hyper, jacobi, legendre
from sympy_extras.functions.special.polynomials import hermite_prob

x = Symbol('x')
n = Symbol('n')
k = Symbol('k', integer=True)


def test_reflection_of_the_polynomials_for_an_integer_degree_only() -> None:
    # legendre(n, -x) was (-1)**n*legendre(n, x) for any symbol n (SymPy's too): the functions of a
    # noninteger degree have no parity, legendre(1/2, -3/10) is 0.3398... and (-1)**(1/2)*legendre(1/2, 3/10)
    # is 0.7009...*I
    two: list[Callable[[Expr, Expr], Expr]] = [legendre, chebyshevt, chebyshevu, hermite, hermite_prob]
    for f in two:
        assert f(n, -x).args == (n, -x), f
        assert f(k, -x) == (-1)**k*f(k, x), f
        value = complex(f(n, -x).subs(n, Rational(1, 2)).subs(x, Rational(3, 10)).evalf(20))
        wrong = complex(((-1)**n*f(n, x)).subs(n, Rational(1, 2)).subs(x, Rational(3, 10)).evalf(20))
        assert abs(value.imag) < 1e-15 and abs(value - wrong) > 0.1, f
    a, b = Symbol('a'), Symbol('b')
    assert jacobi(n, a, b, -x).args == (n, a, b, -x) and jacobi(k, a, b, -x) == (-1)**k*jacobi(k, b, a, x)
    assert gegenbauer(n, a, -x).args == (n, a, -x) and gegenbauer(k, a, -x) == (-1)**k*gegenbauer(k, a, x)
    assert abs(complex(legendre(n, -x).subs(n, Rational(1, 2)).subs(x, Rational(3, 10)).evalf(20))
               - complex(mpmath.legendre(0.5, -0.3))) < 1e-14
    assert abs(mpmath.jacobi(0.5, 0.2, 0.7, -0.3) - (-1)**0.5*mpmath.jacobi(0.5, 0.7, 0.2, 0.3)) > 0.1
    assert abs(mpmath.gegenbauer(0.5, 0.7, -0.3) - (-1)**0.5*mpmath.gegenbauer(0.5, 0.7, 0.3)) > 0.1
    # for the integers the identity holds
    for degree in range(5):
        assert legendre(k, -x).subs(k, degree).doit().expand() == legendre(degree, -x).expand()


def test_limit_of_hyper_in_its_parameters() -> None:
    # (sympy/sympy#31017 C5) hyper([x], [2], 1).as_leading_term(x) was the function itself, and its
    # limit at 0 raised NotImplementedError (the mrv of a hyper); SymPy raises AttributeError
    assert hyper([x], [2], 1).as_leading_term(x) == 1
    assert limit(hyper([x], [2], 1), x, 0) == 1 and limit(hyper([x], [2], 1), x, 0, '-') == 1
    assert limit(x*hyper([x], [2], 1), x, 0) == 0
    at_one = limit(hyper([x], [2], 1), x, 1)
    assert not at_one.has(x) and abs(complex(at_one.evalf(20)) - complex(mpmath.hyp1f1(1, 2, 1))) < 1e-15
    assert abs(mpmath.hyp1f1(mpmath.mpf(1) + mpmath.mpf(10)**-12, 2, 1) - mpmath.hyp1f1(1, 2, 1)) < 1e-11
    inside = limit(hyper([1, x], [3], Rational(1, 2)), x, 1)
    assert abs(complex(inside.evalf(20)) - complex(mpmath.hyp2f1(1, 1, 3, 0.5))) < 1e-15
    # on the circle of convergence at 1 with re(sum(bq) - sum(ap)) > 0 (Gauss)
    gauss = limit(hyper([x, 1], [3], x), x, 1, '-')
    assert abs(complex(gauss.evalf(20)) - 2) < 1e-15
    assert abs(mpmath.hyp2f1(1 - mpmath.mpf(10)**-7, 1, 3, 1 - mpmath.mpf(10)**-7) - 2) < 1e-5
    # no value where the function is not continuous in the parameters: the circle of convergence
    # without the condition (a lower parameter at a nonpositive integer was in this list: it has a
    # pole there, test_limit_of_hyper_at_a_pole_of_a_lower_parameter)
    for e in [hyper([x + 1, 1], [2], 1 - x)]:
        try:
            e.as_leading_term(x)
        except NotImplementedError:
            continue
        raise AssertionError(e)


def test_limit_of_hyper_at_a_pole_of_a_lower_parameter() -> None:
    # limit(hyper([1], [x], 1/2), x, 0) raised NotImplementedError("Don't know how to calculate the mrv
    # of 'hyper((1,), (1/_p,), 1/2)'"): the function has a simple pole where a lower parameter is a
    # nonpositive integer -m, with the residue (-1)**m*(a)_(m+1)*z**(m+1)/(m!*(m+1)!)*hyper(a+m+1; m+2; z)
    from sympy_extras.core import oo
    from sympy_extras.core.limits import Limit
    from sympy_extras.functions import exp, gamma
    half = Rational(1, 2)
    f = hyper([1], [x], half)
    assert limit(f, x, 0) == oo and limit(f, x, 0, '-') == -oo
    assert limit(f, x, -1) == -oo and limit(f, x, -1, '-') == oo
    assert limit(x*f, x, 0) == exp(half)/2 == limit(f/gamma(x), x, 0)
    tiny = mpmath.mpf(10)**-10
    assert abs(tiny*mpmath.hyp1f1(1, tiny, 0.5) - mpmath.exp(0.5)/2) < 1e-8
    with mpmath.workdps(40):
        assert abs(-tiny*mpmath.hyp1f1(1, -1 - tiny, 0.5) + mpmath.exp(0.5)/4) < 1e-8
    assert limit((x + 1)*f, x, -1) == -exp(half)/4
    assert limit(hyper([1], [x**2], half), x, 0, '-') == oo and limit(hyper([1], [1/x], half), x, oo) == oo
    assert limit(x*hyper([1, 1], [x], half), x, 0) == 2
    assert abs(tiny*mpmath.hyp2f1(1, 1, tiny, 0.5) - 2) < 1e-8
    # another lower parameter, m = 3
    residue = limit(x*hyper([1], [x - 3, Rational(1, 3)], 2), x, 0)
    with mpmath.workdps(40):
        numeric = tiny*mpmath.hyper([1], [tiny - 3, mpmath.mpf(1)/3], 2)
    assert not residue.has(x) and abs(complex(residue.evalf(20)) - complex(numeric)) < 1e-7
    # a polynomial (an upper parameter -j) has no pole for j <= m, and one for j > m
    assert limit(hyper([-1], [x], half), x, -1) == Rational(3, 2) == limit(hyper([-1], [x], half), x, -1, '-')
    assert limit(hyper([-1], [x], half), x, -2) == Rational(5, 4)
    assert limit(hyper([-2], [x], half), x, -1) == -oo and limit(hyper([-1], [x], half), x, 0) == -oo
    with mpmath.workdps(40):
        assert abs(mpmath.hyp1f1(-1, -1 + tiny, 0.5) - 1.5) < 1e-8
    # what is not of these kinds is not found, and it does not raise: the argument outside the circle of
    # convergence (the cases with an upper parameter tending to a nonpositive integer too, an argument
    # tending to 0 with the lower parameter and parameters tending to infinity, which were in this list,
    # are found since the fifth pass: test_limit_of_hyper_fifth_pass)
    for e in [hyper([1, 1], [x], 2)]:
        assert isinstance(limit(e, x, 0), Limit), e
    assert abs(mpmath.hyp1f1(1, tiny, tiny) - 2) < 1e-8


def test_limit_of_hyper_fifth_pass() -> None:
    # sympy/sympy#31017 C5, fifth pass: the limits with the variable in a parameter which stayed
    # unevaluated, each against mpmath near the point
    from sympy_extras.core import oo
    from sympy_extras.core.limits import Limit
    from sympy_extras.functions import besseli, exp
    half = Rational(1, 2)
    tiny = mpmath.mpf(10)**-10
    big = mpmath.mpf(10)**10

    def close(value: Expr, numeric: mpmath.mpf, tolerance: float = 1e-7) -> bool:
        return not value.has(x) and abs(complex(value.evalf(20)) - complex(numeric)) < tolerance

    with mpmath.workdps(40):
        # an upper parameter tending to -j and a lower one to -m, j <= m: the terms from z**(m + 1) on
        # have the limit of (a + j)/(b + m) as a factor
        assert limit(hyper([1, x - 1], [x - 2], half), x, 0) == 1
        assert abs(mpmath.hyp2f1(1, tiny - 1, tiny - 2, 0.5) - 1) < 1e-7
        found = limit(hyper([x], [2*x], half), x, 0)
        assert close(found, mpmath.hyp1f1(tiny, 2*tiny, 0.5))
        found = limit(hyper([x], [2*x], 1), x, 0)
        assert found == half + exp(1)/2 and close(found, mpmath.hyp1f1(tiny, 2*tiny, 1))
        assert limit(hyper([x**2 - 1], [x - 1], half), x, 0) == Rational(3, 2)
        assert abs(mpmath.hyp1f1(tiny**2 - 1, tiny - 1, 0.5) - 1.5) < 1e-7
        assert limit(hyper([x - 1], [x**2 - 1], half), x, 0) == oo
        assert mpmath.hyp1f1(tiny - 1, tiny**2 - 1, 0.5) > 10**8
        # an argument tending to 0 with the lower parameter
        assert limit(hyper([1], [x], x), x, 0) == 2 and limit(hyper([1, 1], [2, x], x), x, 0) == Rational(3, 2)
        assert abs(mpmath.hyper([1, 1], [2, tiny], tiny) - 1.5) < 1e-7
        assert limit(hyper([1], [x**2], x), x, 0) == oo and limit(hyper([1], [x], x**2), x, 0) == 1
        # analytic in the parameters at a fixed argument off the circle of convergence
        assert limit(hyper([1, x], [2], 2), x, 0) == 1
        assert abs(mpmath.hyp2f1(1, tiny, 2, 2) - 1) < 1e-7
        assert limit(hyper([1, x - 2], [2], 3), x, 0) == 1 and abs(mpmath.hyp2f1(1, tiny - 2, 2, 3) - 1) < 1e-7
        # parameters tending to infinity (confluence): the terms tend to those of the function of the other
        # parameters at lim z*prod(A)/prod(B)
        assert limit(hyper([1], [x], 1), x, oo) == 1 and abs(mpmath.hyp1f1(1, big, 1) - 1) < 1e-7
        assert limit(hyper([x], [1], 1/x), x, oo) == besseli(0, 2)
        assert abs(mpmath.hyp1f1(big, 1, 1/big) - mpmath.besseli(0, 2)) < 1e-7
        assert limit(hyper([1/x], [2], x), x, 0) == besseli(1, 2)
        assert limit(hyper([x], [2*x], 1), x, oo) == exp(half)
        assert abs(mpmath.hyp1f1(big, 2*big, 1) - mpmath.exp(0.5)) < 1e-7
        found = limit(hyper([1, x], [2], 1/(2*x)), x, oo)
        assert close(found, mpmath.hyp2f1(1, big, 2, 1/(2*big)))
        assert limit(hyper([1], [x**2], x), x, oo) == 1
    # not found: no dominating series (the limit of the argument on the circle of convergence or
    # outside); hyper([x], [x + 1], 1) and the difference which cancels x*(hyper([1], [x], 1) - 1), which
    # were in this list, are found since the sixth pass (test_limit_of_hyper_sixth_pass)
    # (hyper([1], [x], x) was in this list too: it is equivalent to sqrt(pi*x/2), by the uniform behaviour
    # of the incomplete gamma functions, see test_kummer_function_with_its_parameter_and_argument_moving in
    # core/tests/test_limits.py)
    assert limit(hyper([1], [x], x), x, oo) == oo and mpmath.hyp1f1(1, 10**4, 10**4) > 100
    for e in [hyper([1, x], [2], half)]:
        assert isinstance(limit(e, x, oo), Limit), e
    assert isinstance(limit((hyper([1, x - 1], [x - 2], half) - 1)/x, x, 0), Limit)


def test_limit_of_hyper_sixth_pass() -> None:
    # sympy/sympy#31017 C5, sixth pass: the limits which stayed unevaluated, each against mpmath
    from sympy_extras.core import E, oo
    from sympy_extras.core.limits import Limit
    from sympy_extras.functions import exp
    from sympy_extras.functions.special.hyper import Hyper
    half = Rational(1, 2)
    big = mpmath.mpf(10)**6
    # an upper parameter with a lower one which is larger, both tending to infinity: (A)_k/(B)_k <= 1
    assert limit(hyper([x], [x + 1], 1), x, oo) == E
    assert abs(mpmath.hyp1f1(big, big + 1, 1) - mpmath.e) < 1e-5
    assert limit(hyper([x, 1], [x + 1], half), x, oo) == 2
    assert abs(mpmath.hyp2f1(big, 1, big + 1, 0.5) - 2) < 1e-5
    assert limit(hyper([x, x], [x + 1, x + 2], 3), x, oo) == exp(3)
    assert abs(mpmath.hyper([big, big], [big + 1, big + 2], 3) - mpmath.exp(3)) < 1e-3
    # not without a dominating series (it diverges at 1; hyper([x], [x - 1], 1), with the lower parameter
    # smaller, was in this list until the seventh pass)
    for e in [hyper([x, 1], [x + 1], 1), hyper([x, x], [x + 1], half)]:
        assert isinstance(limit(e, x, oo), Limit), e
    # differences which cancel: when z*prod(A)/prod(B) tends to 0, the term k of the series is of the order
    # k, and the function has the expansion of its first terms, 1 + 1/x + 1/(x*(x + 1)) + ...
    assert limit(x*(hyper([1], [x], 1) - 1), x, oo) == 1
    assert abs(big*(mpmath.hyp1f1(1, big, 1) - 1) - 1) < 1e-5
    assert limit(x**2*(hyper([1], [x], 1) - 1 - 1/x), x, oo) == 1
    assert limit(x*(hyper([2], [x], 3) - 1), x, oo) == 6
    assert limit(x*(x*(hyper([2], [x], 3) - 1) - 6), x, oo) == 27
    with mpmath.workdps(40):
        assert abs(big*(big*(mpmath.hyp1f1(2, big, 3) - 1) - 6) - 27) < 1e-3
    assert limit(x*(hyper([x], [x**2], 1) - 1), x, oo) == 1
    assert limit(x**2*(hyper([1], [x**2], 1) - 1), x, oo) == 1
    # (with a limit which is not 0 the expansion was not known until the seventh pass:
    # test_limit_of_hyper_seventh_pass)
    # a constant which is a polynomial, hyper((-2,), (3,), 1/2) = 11/16, in a difference which cancels:
    # oo*sign(11/16 - hyper((-2,), (3,), 1/2)) before, and the limit is finite (0.13612...)
    assert Hyper([-2], [3], half).terminating_value() == Rational(11, 16)
    assert Hyper([-2], [-1], half).terminating_value() is None and Hyper([2], [3], half).terminating_value() is None
    for direction in ('+', '-'):
        for constant in (hyper([-2], [3], half), Hyper([-2], [3], half)):
            found = limit((hyper([x - 2], [3], half) - constant)/x, x, 0, direction)
            assert found.is_infinite is not True and not found.has(oo) and not found.has(Limit), found
    tiny = mpmath.mpf(10)**-10
    with mpmath.workdps(40):
        slope = (mpmath.hyp1f1(tiny - 2, 3, 0.5) - mpmath.mpf(11)/16)/tiny
    assert abs(slope - 0.136126) < 1e-5
    assert limit(hyper([-2], [3], half) - Rational(11, 16) + x, x, 0) == 0
    assert limit(hyper([-2], [3], x)/x**2, x, oo) == Rational(1, 12)


def test_series_of_hyper_in_a_parameter() -> None:
    # found with sympy/sympy#31017 C5: the series was nan (hyperexpand wrote the function under the
    # derivative as (2**(xi + 1) - 2)/xi, and Subs evaluated it at xi = 0)
    from sympy_extras.core import nan
    from sympy_extras.functions import log
    half = Rational(1, 2)
    series = hyper([x + 1, 1], [2], half).series(x, 0, 2)
    assert not series.has(nan) and abs(complex(series.removeO().subs(x, 0).evalf(20)) - 2*mpmath.log(2)) < 1e-15
    assert hyper([x, 1], [2], half).series(x, 0, 2).removeO() == 1 + x*(1 - log(2))
    # the limit of a difference which cancels: oo*sign(11/16 - hyper((-2,), (3,), 1/2)) before
    found = limit((hyper([x - 2], [3], half) - Rational(11, 16))/x, x, 0)
    assert found.is_infinite is not True and not found.has(nan)


def test_limit_of_hyper_seventh_pass() -> None:
    # sympy/sympy#31017 C5, seventh pass: the limits which the sixth pass left unevaluated (Limit nodes),
    # each against mpmath
    from sympy_extras.core import E, oo, sqrt
    from sympy_extras.core.limits import Limit
    from sympy_extras.functions import exp
    half = Rational(1, 2)
    big = mpmath.mpf(10)**5
    # the expansion when z*prod(A)/prod(B) tends to w != 0: the term k is the term of the limiting series
    # times a factor with an expansion whose coefficients are polynomials in k, and sum(k**j*T_k) is
    # (w*d/dw)**j of the limiting function. hyper((x,), (x + 1,), 1) = E*(1 - 1/x + 2/x**2 - ...)
    assert limit(x*(hyper([x], [x + 1], 1) - E), x, oo) == -E
    assert limit(x**2*(hyper([x], [x + 1], 1) - E + E/x), x, oo) == 2*E
    assert limit(hyper([x], [x + 1], 1) - hyper([x], [x + 2], 1), x, oo) == 0
    assert limit(x*(hyper([x], [x + 1], 1) - hyper([x], [x + 2], 1)), x, oo) == E
    assert limit(x*(hyper([x, 1], [x + 1], half) - 2), x, oo) == -2
    assert limit(x*(hyper([x], [2*x], 1) - exp(half)), x, oo) == exp(half)/16
    with mpmath.workdps(40):
        assert abs(big*(mpmath.hyp1f1(big, big + 1, 1) - mpmath.e) + mpmath.e) < 1e-3
        assert abs(big**2*(mpmath.hyp1f1(big, big + 1, 1) - mpmath.e + mpmath.e/big) - 2*mpmath.e) < 1e-3
        assert abs(big*(mpmath.hyp1f1(big, big + 1, 1) - mpmath.hyp1f1(big, big + 2, 1)) - mpmath.e) < 1e-3
        assert abs(big*(mpmath.hyp2f1(big, 1, big + 1, 0.5) - 2) + 2) < 1e-3
        assert abs(big*(mpmath.hyp1f1(big, 2*big, 1) - mpmath.exp(0.5)) - mpmath.exp(0.5)/16) < 1e-3
    # an upper parameter with a lower one which differs from it by a number, of either sign: (A)_k/(B)_k is
    # bounded by a power of k; a finite upper parameter with a lower one tending to infinity: (a)_k/(B)_k <= 1
    assert limit(hyper([x], [x - 1], 1), x, oo) == E
    assert limit(hyper([x, x], [x - 1, x + 3], 1), x, oo) == E
    assert limit(hyper([1, 1], [x], half), x, oo) == 1
    assert limit(x*(hyper([1, 1], [x], half) - 1), x, oo) == half
    assert limit(hyper([1, 2, 3], [x, x], half), x, oo) == 1
    assert abs(mpmath.hyp1f1(big, big - 1, 1) - mpmath.e) < 1e-3 and abs(mpmath.hyp2f1(1, 1, big, 0.5) - 1) < 1e-3
    assert abs(big*(mpmath.hyp2f1(1, 1, big, 0.5) - 1) - 0.5) < 1e-3
    # at +oo the variable is positive: sqrt(1/z)*sqrt(z) in the leading term
    assert limit(sqrt(x)*(hyper([1], [sqrt(x)], 1) - 1), x, oo) == 1
    assert abs(mpmath.sqrt(big)*(mpmath.hyp1f1(1, mpmath.sqrt(big), 1) - 1) - 1) < 1e-2
    # still not found: z*prod(A)/prod(B) tends to infinity
    assert isinstance(limit(hyper([x], [sqrt(x)], 1), x, oo), Limit)


def test_parameter_derivative_of_a_terminating_hyper() -> None:
    # sympy/sympy#31017 C5, seventh pass: limit((hyper((x - 2,), (3,), 1/2) - hyper((-2,), (3,), 1/2))/x, x, 0)
    # was the unevaluated Subs(Derivative(hyper((xi - 2,), (3,), 1/2), xi), xi, 0). The derivative of (a)_k at
    # a = -m is a finite sum of differences of harmonic numbers for k <= m, and (-1)**m*m!*(k - m - 1)! beyond:
    # a finite sum and one hypergeometric series at fixed parameters, in closed form when it has one
    from sympy_extras.core.function import Derivative, Subs
    from sympy_extras.functions.special.hyper import Hyper, _parameter_derivative
    half = Rational(1, 2)
    xi = Symbol('xi')
    cases: list[tuple[Hyper, Callable[[mpmath.mpf], mpmath.mpf]]] = [
        (Hyper([xi - 2], [3], half), lambda a: mpmath.hyp1f1(a - 2, 3, 0.5)),
        (Hyper([xi - 1], [3], half), lambda a: mpmath.hyp1f1(a - 1, 3, 0.5)),
        (Hyper([xi], [3], half), lambda a: mpmath.hyp1f1(a, 3, 0.5)),
        (Hyper([3*xi - 3, half], [Rational(5, 2), 2], -2), lambda a: mpmath.hyp2f2(3*a - 3, 0.5, 2.5, 2, -2)),
        (Hyper([-xi - 1, 2], [Rational(1, 3)], Rational(1, 3)),
         lambda a: mpmath.hyp2f1(-a - 1, 2, mpmath.mpf(1)/3, mpmath.mpf(1)/3)),
        (Hyper([xi - 3, -1], [5], 4), lambda a: mpmath.hyp2f1(a - 3, -1, 5, 4))]
    for node, function in cases:
        value = _parameter_derivative(node, xi, Integer(0))
        assert value is not None and not value.has(Subs, Derivative) and not value.free_symbols, node
        with mpmath.workdps(30):
            expected = mpmath.diff(function, 0)
        numeric = complex(value.evalf(20))
        assert abs(numeric - complex(expected)) < 1e-10, (node, value)
        found = limit((hyper(node.ap, node.bq, node.argument).subs(xi, x) - node.subs(xi, 0))/x, x, 0)
        assert not found.has(Subs, Derivative) and abs(complex(found.evalf(20)) - complex(expected)) < 1e-10, node
    # not of this kind: the parameter is not a nonpositive integer at the point, a lower parameter moves,
    # the series diverges
    assert _parameter_derivative(Hyper([xi + half], [3], half), xi, Integer(0)) is None
    assert _parameter_derivative(Hyper([-2], [xi + 3], half), xi, Integer(0)) is None
    assert _parameter_derivative(Hyper([xi - 2, 1], [3], 2), xi, Integer(0)) is None
