"""Oracle tests of the native limits (Gruntz's algorithm) against SymPy."""
import sympy

from sympy_extras.interop import expr_from_sympy, to_sympy
from sympy_extras.core.expr import Expr, as_expr
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.numbers import Integer, zoo
from sympy_extras.core.symbol import Symbol

s = sympy
x = s.Symbol('x')
X = Symbol('x')

CASES = [
    ('sin(x)/x', '0'), ('(1-cos(x))/x**2', '0'), ('(1+1/x)**x', 'oo'), ('x*exp(-x)', 'oo'), ('log(x)/x', 'oo'),
    ('x**x', '0'), ('1/x', '0'), ('exp(1/x)', '0'), ('exp(-1/x)', '0'), ('(exp(x)-1)/x', '0'), ('tan(x)/x', '0'),
    ('atan(x)', 'oo'), ('atan(x)', '-oo'), ('exp(x)/x**100', 'oo'), ('(x**2+x)/(2*x**2-1)', 'oo'),
    ('sqrt(x**2+x)-x', 'oo'), ('x*sin(1/x)', 'oo'), ('(1+x)**(1/x)', '0'), ('x*log(x)', '0'),
    ('exp(x)*(exp(1/x - exp(-x)) - exp(1/x))', 'oo'), ('exp(exp(x))/exp(exp(x - exp(-x)))', 'oo'),
    ('gamma(1/x)*x', 'oo'), ('erf(x)', 'oo'), ('x**(1/x)', 'oo'), ('log(log(x))/log(x)', 'oo'),
    ('sinh(x)/exp(x)', 'oo'), ('tanh(x)', 'oo'), ('asin(x)/x', '0'), ('(3**x+5**x)**(1/x)', 'oo'),
    ('x**2*(exp(1/x)-1-1/x)', 'oo'), ('factorial(x)/x**x', 'oo'), ('Abs(x)/x', '0'), ('sign(x)', '0'),
    ('1/(x-1)', '1'), ('(sin(x)-x)/x**3', '0'), ('exp(-x)*sin(x)', 'oo'), ('loggamma(x)/x', 'oo'),
    ('Ei(x)*exp(-x)*x', 'oo'), ('acot(x)', '0'), ('sqrt(1-cos(x))/x', '0'), ('(1/x)**(1/log(1/x))', '0'),
]


def test_limits_match_sympy() -> None:
    for text, point in CASES:
        e = s.sympify(text)
        z0 = s.sympify(point)
        for d in (('+',) if point in ('oo', '-oo') else ('+', '-')):
            want = str(s.limit(e, x, z0, d))
            got = str(to_sympy(limit(expr_from_sympy(e), X, expr_from_sympy(z0), d), evaluate=False))
            assert got == want, (text, point, d)


def test_limit_node() -> None:
    from sympy_extras.functions.elementary.trigonometric import sin
    node = Limit(sin(X) / X, X, 0)
    assert str(node) == "Limit(sin(x)/x, x, 0, dir='+')"
    assert node.doit() == 1
    assert to_sympy(node, evaluate=False) == s.Limit(s.sin(x) / x, x, 0)
    assert expr_from_sympy(s.Limit(s.sin(x) / x, x, 0)) == node


def test_limit_through_a_hypergeometric_function() -> None:
    # mrv raised NotImplementedError ("Don't know how to calculate the mrv
    # of 'hyper(...)'") because Hyper is not an Application of the core,
    # so the limit stayed unevaluated where SymPy's gruntz treats hyper as
    # a Function (test_definite's binomial differentials lost their value)
    from sympy_extras.core.numbers import Rational
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.special.hyper import hyper
    t = Symbol('t')
    h = hyper([Rational(-7, 4), Rational(1, 2)], [Rational(-3, 4)], 1/(5*t**2))
    e = 2*sqrt(5)*t*sqrt(t**7/(1 - 5*t**2))*sqrt(5 - 1/t**2)*h/35
    value = limit(e, t, Rational(-1, 2), '-')
    expected = -sqrt(10)*hyper([Rational(-7, 4), Rational(1, 2)], [Rational(-3, 4)], Rational(4, 5))/280
    assert value == expected
    T = s.Symbol('t')
    assert to_sympy(value) == s.limit(to_sympy(e), T, s.Rational(-1, 2), '-')


def test_logarithms_of_products_cancel_in_the_leading_term() -> None:
    # expand split log(a*(-1 - I)) only after distributing the product into
    # -a - a*I, so the leading term of I*log(a*(-1 + I))/2 - I*log(a*(-1 - I))/2
    # (a < 0) stayed a sum of logarithms instead of SymPy's pi/4
    from sympy_extras.core.numbers import I
    from sympy_extras.core.symbol import Dummy
    from sympy_extras.functions import log
    a = Dummy('a', negative=True)
    t = Dummy('t', positive=True)
    from sympy_extras.core.power import sqrt
    r = sqrt(a**2 - t**2*a**2)/(t + 1)
    e = -a*(-I*log(-I*a + r)/2 + I*log(I*a + r)/2)
    from sympy_extras.core.numbers import pi
    assert limit(e, t, 0, '+') == -pi*a/4


def test_a_step_away_from_its_jump() -> None:
    # the bug (SymPy 1.14's too): limit(Heaviside(x - 1), x, 0, '+') and
    # E*Heaviside(x - 1) did not finish, gruntz expanding the step at -1,
    # whose Taylor terms are all zero, ever further
    from sympy_extras.core import E, Integer
    from sympy_extras.functions import Heaviside
    assert limit(E * Heaviside(X - 1), X, Integer(0), '+') == 0
    assert limit(Heaviside(X - 1), X, Integer(0), '-') == 0
    assert limit(X * Heaviside(X - 1), X, Integer(2), '-') == 2
    assert limit(Heaviside(1 / X), X, Integer(0), '-') == 0
    assert limit(Heaviside(1 / X), X, Integer(0), '+') == 1


def test_expint_at_infinity_keeps_the_branch_of_ei() -> None:
    # the bug (SymPy 1.14's, issue #25): limit(x*exp(x)*expint(2, x), x, oo)
    # was -oo*I, the series of Ei(exp_polar(I*pi)/w) dropping its I*pi;
    # natively the series raised PoleError and the limit stayed unevaluated
    from sympy_extras.core import Integer, oo
    from sympy_extras.functions import exp, expint
    P = Symbol('x', positive=True)
    assert limit(P * exp(P) * expint(2, P), P, oo) == 1
    assert limit(X * exp(X) * expint(5, X), X, oo) == 1
    assert limit(X * (X * exp(X) * expint(1, X) - 1), X, oo) == -1
    assert limit(expint(2, X), X, oo) == 0
    assert limit(X * exp(X) * expint(2, 2 * X), X, oo) == 0
    assert limit(X**2 * exp(X) * expint(3, X), X, oo) == oo
    assert limit(expint(1, X) / expint(2, X), X, oo) == Integer(1)


def test_one_sided_limit_of_a_positive_variable() -> None:
    # z = z0 + z kept the assumptions of z: with u positive, u -> 1 from the
    # left went to 1 from the right in the shifted variable, so the
    # logarithms and roots took the branch of u > 1; SymPy 1.14 gives
    # log(2)/2 - I*pi for the real expression below, whose limit is
    # log(2)/2 (sympy-extras#25)
    from sympy_extras.core import I, pi
    from sympy_extras.core.numbers import Integer, Rational
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import Abs, atanh, log, sqrt
    u = Symbol('u', positive=True)
    one = Integer(1)
    assert limit(sqrt(u - 1)/sqrt(1 - u), u, one, '-') == I
    assert limit(log(u - 1) - log(1 - u), u, one, '-') == I*pi
    e = (-log(Abs(u - 1)) - atanh(u)/2 + u*log(Abs(u - 1))/2 - u**2*atanh(u)/2
         - log(u + 1)*atanh(u)/2 - log(Abs(u - 1))*atanh(u)/2
         + u**2*log(u + 1)*atanh(u)/2 + u**2*log(Abs(u - 1))*atanh(u)/2 + log(u + 1))
    found = limit(e, u, one, '-')
    near = numeric_value(e.subs(u, 1 - Rational(1, 10**12)), 80)
    value = numeric_value(found, 80)
    assert near is not None and value is not None and abs(complex(value) - complex(near)) < 1e-9
    # the same from the right of a variable without assumptions
    w = Symbol('w')
    assert limit(sqrt(w - 1)/sqrt(1 - w), w, one, '-') == I


def test_limit_with_the_absolute_value_of_a_complex_parameter() -> None:
    # sympy/sympy#31275, V211: the limit is re(y)/Abs(y); SymPy's sign(y) is it for a real y only
    # (at y = 1 + 2*I: 1/sqrt(5), and sign(y) is not real)
    from sympy_extras.core import I, Integer
    from sympy_extras.core.evalf import to_complex
    from sympy_extras.functions import abs_, sign
    y, r = Symbol('y'), Symbol('r', real=True)
    e = (abs_(X + y) - abs_(X - y))/(2*X)
    found = limit(e, X, 0)
    assert abs(to_complex(found.subs(y, Integer(1) + 2*I)) - 5**-0.5) < 1e-12
    assert abs(to_complex(found.subs(y, Integer(-3) + I/2)) - (-3/abs(-3 + 0.5j))) < 1e-12
    assert limit(e.subs(y, r), X, 0) == sign(r)
    assert limit(e.subs(y, I), X, 0) == 0


def test_absolute_value_of_an_argument_real_where_defined() -> None:
    # sin(1 + 1/x) is not known real on a real x (at x = 0 it is undefined), but its imaginary part
    # is 0: its modulus sqrt(sin(...)**2) gave Abs(sin(...)) back on a new real x, without end
    import pytest
    from sympy_extras.core import Integer
    from sympy_extras.core.coreerrors import PoleError
    from sympy_extras.functions import abs_, sin
    x = Symbol('x', positive=True)
    with pytest.raises(PoleError):
        abs_(sin(Integer(1) + 1/x)).nseries(x, n=3)


def test_exponentials_of_one_class_with_symbolic_ratio() -> None:
    # exp(a*x) and exp(b*x) are of one comparability class and the
    # leading term of their sum depends on the sign of a - b: the limit of
    # log(n**a + n**b)/log(n) is max(a, b), and b was returned (so that
    # a = 3, b = 2 gave 2); SymPy does the same (sympy/sympy#31017, W7)
    from sympy.testing.pytest import raises
    from sympy_extras.core import oo
    from sympy_extras.core.gruntz import gruntz
    from sympy_extras.functions import exp, log
    n, a, b = Symbol('n', positive=True), Symbol('a', positive=True), Symbol('b', positive=True)
    raises(NotImplementedError, lambda: gruntz(log(n**a + n**b)/log(n), n, oo))
    raises(NotImplementedError, lambda: gruntz((exp(a*n) + exp(b*n))*exp(-b*n), n, oo))
    raises(NotImplementedError, lambda: gruntz(log(exp(a*n) + exp(b*n)) - b*n, n, oo))
    raises(NotImplementedError, lambda: limit(log(n**a + n**b)/log(n), n, oo))
    # with numbers, and where the symbolic ratio does not matter
    assert limit(log(n**3 + n**2)/log(n), n, oo) == 3
    assert limit(log(n**a + n**(2*a))/log(n), n, oo) == 2*a
    assert limit(exp(a*n)*exp(b*n)/(exp((a + b)*n) + 1), n, oo) == 1
    assert limit(n**a*exp(-b*n), n, oo) == 0


def test_limits_of_hypergeometric_functions_through_their_closed_forms() -> None:
    # limit(hyper((1, 1), (2,), -x), x, oo) and the like stayed unevaluated (the function has no leading term
    # where its argument is infinite, nor at the singular point 1): the limit is that of the closed form of
    # hyperexpand, log(x + 1)/x here, when the closed form has the values of the function on the way
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import exp, hyper
    x = Symbol('x')
    half = Rational(1, 2)
    assert limit(hyper([1, 1], [2], -x), x, oo) == 0 and limit(x*hyper([1, 1], [2], -x), x, oo) == oo
    assert limit(hyper([1], [2], x), x, oo) == oo and limit(hyper([1], [2], -x), x, oo) == 0
    assert limit(x*hyper([1], [2], -x), x, oo) == 1 and limit(hyper([1], [2], x), x, -oo) == 0
    assert limit(x*hyper([half, 1], [3*half], -x**2), x, oo) == pi/2
    assert limit(x*hyper([half], [3*half], -x**2), x, oo) == sqrt(pi)/2
    assert limit(hyper([1, 1], [2], x), x, 1, '-') == oo
    assert limit(hyper([half, half], [3*half], x), x, 1, '-') == pi/2
    assert limit(hyper([half, 1], [2], 1 - 1/x), x, oo) == 2
    # against the values of the functions far on the way
    assert abs(1000*mpmath.hyp1f1(1, 2, -1000) - 1) < 1e-12
    assert abs(1e4*mpmath.hyp2f1(0.5, 1, 1.5, -1e8) - mpmath.pi/2) < 1e-3
    assert abs(mpmath.hyp2f1(0.5, 0.5, 1.5, 1 - 1e-12) - mpmath.pi/2) < 1e-5
    # the limit of x*exp(-x)*hyper((1,), (2,), x) was 0 (SymPy's too): the function was its own leading term,
    # as if it were bounded, and Gruntz's algorithm put it in the class of x. The product is 1 - exp(-x)
    assert limit(x*exp(-x)*hyper([1], [2], x), x, oo) == 1
    assert abs(50*mpmath.exp(-50)*mpmath.hyp1f1(1, 2, 50) - 1) < 1e-12
    assert limit(exp(-x)*hyper([1], [2], x), x, oo) == 0
    # where there is no closed form the limit stays
    assert isinstance(limit(hyper([1, x], [2], Rational(1, 3)), x, oo), Limit)
    # (oo since the uniform behaviour of the incomplete gamma functions is known, see
    # test_kummer_function_with_its_parameter_and_argument_moving; a Limit before)
    assert limit(hyper([1], [x], x), x, oo) == oo
    # (without a closed form: 0 since the behaviour at infinity is known, see
    # test_hypergeometric_functions_by_their_behaviour_at_infinity; a Limit before)
    assert limit(hyper([Rational(1, 3), Rational(1, 5)], [Rational(1, 7)], -x), x, oo) == 0


def test_hypergeometric_functions_at_the_singular_point_1() -> None:
    # limit(hyper((1, 1), (3,), x), x, 1, '-') was zoo (SymPy 1.14 too): the function was its own leading term at
    # the singular point and its series there was the one by the derivatives, 2 + zoo*x. By the excess
    # s = sum(bq) - sum(ap): the value at 1 (Gauss for a 2F1), -C*log(1 - z), C*gamma(-s)*(1 - z)**s
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import gamma, hyper, log
    x = Symbol('x')
    half, third = Rational(1, 2), Rational(1, 3)
    assert limit(hyper((1, 1), (3,), x), x, 1, '-') == 2
    assert abs(mpmath.hyp2f1(1, 1, 3, 1 - mpmath.mpf(10)**-12) - 2) < 1e-9
    assert limit(hyper((-half, half), (1,), x), x, 1, '-') == 2/pi
    assert abs(mpmath.hyp2f1(-0.5, 0.5, 1, 1 - mpmath.mpf(10)**-12) - 2/mpmath.pi) < 1e-9
    assert limit(hyper((1, 1, 1), (2, 2), x), x, 1, '-') == pi**2/6
    assert abs(mpmath.hyper([1, 1, 1], [2, 2], 1 - mpmath.mpf(10)**-12) - mpmath.pi**2/6) < 1e-9
    found = limit(hyper((third, half), (2,), x), x, 1, '-')
    assert abs(complex(found.evalf(20)) - complex(mpmath.hyp2f1(mpmath.mpf(1)/3, 0.5, 2, 1))) < 1e-12
    # Dixon's theorem (DLMF 16.4.4, task MC's summation theorems) gives the value at 1 in closed form; it was
    # the function there before; it equals mpmath's 3F2 at 1 to 30 digits
    assert limit(hyper((half, half, half), (1, 1), x), x, 1, '-') == gamma(Rational(1, 4))**2/(2*pi*gamma(Rational(3, 4))**2)
    # the divergent ones: zoo before for the first, 0 for the second (SymPy: zoo and 0), a Limit for the others
    assert limit(hyper((half, half), (1,), x), x, 1, '-') == oo
    assert limit(sqrt(1 - x)*hyper((1, 1), (3*half,), x), x, 1, '-') == pi/2
    assert abs(mpmath.sqrt(mpmath.mpf(10)**-12)*mpmath.hyp2f1(1, 1, 1.5, 1 - mpmath.mpf(10)**-12) - mpmath.pi/2) < 1e-4
    assert limit(hyper((half, half), (1,), x)/log(1 - x), x, 1, '-') == -1/pi
    with mpmath.workdps(330):
        w = mpmath.mpf(10)**-300
        assert abs(mpmath.hyp2f1(0.5, 0.5, 1, 1 - w)/mpmath.log(w) + 1/mpmath.pi) < 5e-3
    assert limit((1 - x)*hyper((2, 2, 1), (1, 3), x), x, 1, '-') == 2
    assert limit((1 - x)**third*hyper((-half, third, 2), (half, 1), x), x, 1, '-') == -half
    with mpmath.workdps(40):
        w = mpmath.mpf(10)**-16
        assert abs(w**(mpmath.mpf(1)/3)*mpmath.hyper([-0.5, mpmath.mpf(1)/3, 2], [0.5, 1], 1 - w) + 0.5) < 1e-4
    assert limit(hyper((1, 1), (2,), 1 - 1/x)/log(x), x, oo) == 1
    # a power of the function, and the functions which are no factors: by their closed forms, or not at all
    assert limit((1 - x)*hyper((1, 1), (3*half,), x)**2, x, 1, '-') == pi**2/4
    assert limit(x*hyper((half, 1), (3*half,), x**2) - log((1 + x)/(1 - x))/2, x, 1, '-') == 0
    # (a Limit before the constant after the logarithm was known, see
    # test_next_terms_of_hypergeometric_functions_at_the_singular_point_1)
    assert limit(hyper((half, half), (1,), x) + log(1 - x)/pi, x, 1, '-') == 4*log(2)/pi
    # from above the function is on its cut: by the closed form when it has the values of the function there
    # (the function is continuous at 1 for a positive excess; zoo before)
    assert limit(hyper((1, third), (2,), x), x, 1, '+') == 3*half
    assert abs(mpmath.hyp2f1(1, mpmath.mpf(1)/3, 2, 1 + mpmath.mpf(10)**-9) - 1.5) < 1e-5
    # the behaviour itself
    t = Symbol('t', positive=True)
    from sympy_extras.functions.special.hyper import Hyper
    assert Hyper((1, 2), (2,), 1 - t).behaviour_at_one(t) == 1/t
    assert Hyper((half, half), (1,), 1 - t).behaviour_at_one(t) == -log(t)/pi
    assert Hyper((1, 1), (3,), 1 - t).behaviour_at_one(t) == 2
    assert Hyper((1, 2), (4,), 1 - t).behaviour_at_one(t) == gamma(4)*gamma(1)/(gamma(3)*gamma(2))
    assert Hyper((1, t), (2,), 1 - t).behaviour_at_one(t) is None and Hyper((1,), (2,), 1 - t).behaviour_at_one(t) is None


def test_hypergeometric_functions_by_their_behaviour_at_infinity() -> None:
    # the limits of products with a hypergeometric function without a closed form, or whose closed form has a
    # function with an unknown limit, stayed or were wrong: the function is replaced by an equivalent one
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import exp, gamma, hyper, log
    x = Symbol('x')
    half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)
    big = mpmath.mpf(10)**8
    # p = q + 1 at -oo: the least upper parameter
    assert limit(sqrt(x)*hyper((half, half), (1,), -x)/log(x), x, oo) == 1/pi
    huge = mpmath.mpf(10)**300
    assert abs(mpmath.sqrt(huge)*mpmath.hyp2f1(0.5, 0.5, 1, -huge)/mpmath.log(huge) - 1/mpmath.pi) < 5e-3
    # AccumBounds(sqrt(2)/2, 1) before, through cos(atan(sqrt(x))/2) of the closed form
    found = limit(x**quarter*hyper((quarter, 3*quarter), (half,), -x), x, oo)
    assert abs(complex(found.evalf(20)) - mpmath.sqrt(2)/2) < 1e-12
    assert abs(big**0.25*mpmath.hyp2f1(0.25, 0.75, 0.5, -big) - mpmath.sqrt(2)/2) < 1e-3
    # 0 before, through polylog(2, -x) of the closed form
    assert limit(x*hyper((1, 1, 1), (2, 2), -x)/log(x)**2, x, oo) == half
    assert abs(huge*mpmath.hyper([1, 1, 1], [2, 2], -huge)/mpmath.log(huge)**2 - 0.5) < 1e-4
    found = limit(x**third*hyper((third, 2*third), (3*half,), -x), x, oo)
    expected = mpmath.gamma(1.5)*mpmath.gamma(mpmath.mpf(1)/3)/(mpmath.gamma(mpmath.mpf(2)/3)*mpmath.gamma(mpmath.mpf(7)/6))
    assert abs(complex(found.evalf(20)) - expected) < 1e-12
    assert abs(huge**(mpmath.mpf(1)/3)*mpmath.hyp2f1(mpmath.mpf(1)/3, mpmath.mpf(2)/3, 1.5, -huge) - expected) < 1e-6
    assert limit(hyper((third, Rational(1, 5)), (Rational(1, 7),), -x), x, oo) == 0
    # the confluent functions: 1F1 at -oo and at +oo, 0F1 and 1F2 at +oo, 2F0 at -oo
    assert limit(x**third*hyper((third,), (5*quarter,), -x), x, oo) == gamma(5*quarter)/gamma(Rational(11, 12))
    assert abs(big**(mpmath.mpf(1)/3)*mpmath.hyp1f1(mpmath.mpf(1)/3, 1.25, -big)
               - mpmath.gamma(1.25)/mpmath.gamma(mpmath.mpf(11)/12)) < 1e-6
    assert limit(x**Rational(11, 12)*exp(-x)*hyper((third,), (5*quarter,), x), x, oo) == gamma(5*quarter)/gamma(third)
    at = mpmath.mpf(4000)
    assert abs(at**(mpmath.mpf(11)/12)*mpmath.exp(-at)*mpmath.hyp1f1(mpmath.mpf(1)/3, 1.25, at)
               - mpmath.gamma(1.25)/mpmath.gamma(mpmath.mpf(1)/3)) < 1e-4
    assert limit(sqrt(x)*hyper((half,), (1,), -x), x, oo) == 1/sqrt(pi)
    assert limit(sqrt(x)*hyper((half, 1), (), -x), x, oo) == sqrt(pi)
    assert abs(mpmath.sqrt(big)*mpmath.hyper([0.5, 1], [], -big) - mpmath.sqrt(mpmath.pi)) < 1e-3
    assert limit(x*hyper((1, 1), (), -x), x, oo) == oo and limit(x*hyper((1, 1), (), -x)/log(x), x, oo) == 1
    # sqrt(pi)/2 before (SymPy: 0), by a wrong factor in the expansion of exp(-z)*besseli(nu, z)
    assert limit(x**(3*quarter)*exp(-2*sqrt(x))*hyper((), (2,), x), x, oo) == 1/(2*sqrt(pi))
    at = mpmath.mpf(10)**6
    assert abs(at**0.75*mpmath.exp(-2*mpmath.sqrt(at))*mpmath.hyp0f1(2, at) - 1/(2*mpmath.sqrt(mpmath.pi))) < 1e-3
    found = limit(x**(5*quarter)*exp(-2*sqrt(x))*hyper((1,), (2, 2), x), x, oo)
    assert found == 1/(2*sqrt(pi))
    assert abs(at**1.25*mpmath.exp(-2*mpmath.sqrt(at))*mpmath.hyper([1], [2, 2], at) - 1/(2*mpmath.sqrt(mpmath.pi))) < 1e-3
    # the behaviour itself, and where there is none: a coefficient which vanishes, waves of a higher order
    t = Symbol('t', positive=True)
    from sympy_extras.functions.special.hyper import Hyper
    assert Hyper((1, 2), (5*half,), -t).behaviour_at_minus_infinity(t) == 3/(2*t)
    assert Hyper((1, 1, 1), (2, 2), -t).behaviour_at_minus_infinity(t) == log(t)**2/(2*t)
    assert Hyper((1,), (3,), t).behaviour_at_plus_infinity(t) == 2*exp(t)/t**2
    assert Hyper((3*half, half), (half,), -t).behaviour_at_minus_infinity(t) is None
    assert Hyper((1,), (half, 3*half), -t).behaviour_at_minus_infinity(t) is None
    assert Hyper((1, 1), (2,), t).behaviour_at_plus_infinity(t) is None
    # (a Limit before the waves were known, see test_hypergeometric_functions_with_waves_at_minus_infinity)
    assert limit(hyper((1,), (half, 3*half), -x), x, oo) == 0


def test_hypergeometric_functions_with_the_variable_in_the_parameters_at_1() -> None:
    # Gauss's sum with the variable in the parameters where the excess c - a - b is positive on the way (it
    # may vanish in the limit), and the binomial series 1F0: these limits stayed
    import mpmath
    from sympy_extras.core import Rational, oo
    from sympy_extras.functions import hyper
    x = Symbol('x')
    assert limit(hyper((1, 1), (x + 2,), 1), x, 0, '+') == oo
    assert limit(x*hyper((1, 1), (x + 2,), 1), x, 0, '+') == 1
    assert abs(mpmath.mpf(10)**-6*mpmath.hyp2f1(1, 1, 2 + mpmath.mpf(10)**-6, 1) - 1) < 1e-5
    assert limit(hyper((1, x), (x + 2,), 1), x, oo) == oo
    assert limit(hyper((1, x), (x + 2,), 1)/x, x, oo) == 1
    assert abs(mpmath.hyp2f1(1, 10**6, 10**6 + 2, 1)/10**6 - 1) < 1e-5
    assert limit(hyper((1, 1), (x,), 1), x, oo) == 1
    assert limit(hyper((-x,), (), Rational(1, 2)), x, oo) == 0
    assert limit(2**x*hyper((-x,), (), Rational(1, 2)), x, oo) == 1
    # the excess is negative on the way: the sum diverges
    assert isinstance(limit(hyper((x, x), (1,), 1), x, oo), Limit)


def test_meijer_g_functions_through_their_closed_forms() -> None:
    # the closed forms were taken for hyper only: limit(meijerg((), (), (0,), (), x), x, oo), exp(-x), stayed
    import mpmath
    from sympy_extras.core import oo, pi, sqrt, Rational
    from sympy_extras.functions import exp, meijerg
    x = Symbol('x')
    assert limit(meijerg((), (), (0,), (), x), x, oo) == 0
    assert limit(exp(x)*meijerg((), (), (0,), (), x), x, oo) == 1
    # 2*besselk(0, 2*sqrt(x))
    assert limit(x**Rational(1, 4)*exp(2*sqrt(x))*meijerg((), (), (0, 0), (), x), x, oo) == sqrt(pi)
    at = mpmath.mpf(10)**6
    assert abs(mpmath.meijerg([[], []], [[0, 0], []], 3) - 2*mpmath.besselk(0, 2*mpmath.sqrt(3))) < 1e-12
    assert abs(at**0.25*mpmath.exp(2*mpmath.sqrt(at))*2*mpmath.besselk(0, 2*mpmath.sqrt(at)) - mpmath.sqrt(mpmath.pi)) < 1e-3


def test_limits_of_functions_met_in_closed_forms() -> None:
    # found while the closed forms of hypergeometric functions were followed to their limits
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import atan, besseli, besselk, cos, elliptic_e, elliptic_k, exp, log, polylog, sin
    x = Symbol('x')
    # AccumBounds(sqrt(2)/2, 1) and AccumBounds(0, 1) (SymPy 1.14 too): the value of atan(1/x) at x = 0 by
    # substitution is AccumBounds(-pi/2, pi/2), not the limit pi/2 from the right
    assert limit(cos(atan(x)/2), x, oo) == sqrt(2)/2 and limit(cos(atan(x)), x, oo) == 0
    assert limit(sin(atan(x)/2), x, oo) == sqrt(2)/2 and limit(cos(atan(sqrt(x))/2), x, oo) == sqrt(2)/2
    assert limit(sin(atan(x)/2), x, -oo) == -sqrt(2)/2
    # sqrt(pi/2) (SymPy 1.14 too; the factor of besselk): besseli(nu, x) = exp(x)/sqrt(2*pi*x)*(1 - (4*nu**2 - 1)/(8*x)...)
    assert limit(sqrt(x)*exp(-x)*besseli(1, x), x, oo) == 1/sqrt(2*pi)
    assert abs(mpmath.sqrt(500)*mpmath.exp(-500)*mpmath.besseli(1, 500) - 1/mpmath.sqrt(2*mpmath.pi)) < 1e-3
    # a Limit (SymPy 1.14 does not end): the helper took the limit of the order for that of the argument
    assert limit(sqrt(x)*exp(-x)*besseli(0, x), x, oo) == 1/sqrt(2*pi)
    assert limit(x*(sqrt(2*pi*x)*exp(-x)*besseli(1, x) - 1), x, oo) == Rational(-3, 8)
    assert abs(4000*(mpmath.sqrt(2*mpmath.pi*4000)*mpmath.exp(-4000)*mpmath.besseli(1, 4000) - 1) + 0.375) < 1e-3
    assert limit(x*besseli(1, x)*besselk(1, x), x, oo) == Rational(1, 2)
    assert limit(sqrt(x)*exp(x)*besselk(0, x), x, oo) == sqrt(pi/2)
    # 0 (SymPy 1.14 too): polylog(2, -oo) stayed a node which counted as a finite number
    assert limit(polylog(2, -x)/log(x)**2, x, oo) == Rational(-1, 2)
    huge = mpmath.mpf(10)**500
    assert abs(mpmath.polylog(2, -huge)/mpmath.log(huge)**2 + 0.5) < 1e-5
    assert limit(polylog(2, -x), x, oo) == -oo and limit(polylog(2, -x)/x, x, oo) == 0
    assert limit(polylog(3, -x)/log(x)**3, x, oo) == Rational(-1, 6)
    assert polylog(2, -oo) == -oo
    # zoo (SymPy 1.14 too): the complete elliptic integrals at their singular point
    assert limit(elliptic_e(x), x, 1, '-') == 1 and limit(elliptic_k(x), x, 1, '-') == oo
    assert abs(mpmath.ellipe(1 - mpmath.mpf(10)**-12) - 1) < 1e-9
    assert limit(elliptic_k(x)/log(1 - x), x, 1, '-') == Rational(-1, 2)
    assert limit(elliptic_k(1 - 1/x)/log(x), x, oo) == Rational(1, 2)
    with mpmath.workdps(330):
        w = mpmath.mpf(10)**-300
        assert abs(mpmath.ellipk(1 - w)/mpmath.log(w) + 0.5) < 5e-3


def test_piecewise_conditions_which_hold_at_the_point_only() -> None:
    # limit(Piecewise((n, Eq(exp(a/n), 1)), (n**2, True))/n, n, oo) was 1 (SymPy 1.14 too): the first piece,
    # whose equation holds in the limit and, next to it, for a = 0 alone. With a parameter the limit stays;
    # without one the equation fails next to the point, and an inequality has the side of the limit
    from sympy_extras.core import Eq, Ne, oo
    from sympy_extras.functions import exp, sin
    from sympy_extras.functions.elementary.piecewise import Piecewise
    x, a = Symbol('x'), Symbol('a', real=True)
    assert isinstance(limit(Piecewise((x, Eq(exp(a/x), 1)), (x**2, True))/x, x, oo), Limit)
    assert isinstance(limit(Piecewise((x, Eq(a/x, 0)), (x**2, True))/x, x, oo), Limit)
    assert limit(Piecewise((x, Eq(1/x, 0)), (x**2, True))/x, x, oo) == oo
    assert limit(Piecewise((5, Eq(x, 0)), (sin(x)/x, True)), x, 0) == 1
    assert limit(Piecewise((sin(x)/x, Ne(x, 0)), (5, True)), x, 0) == 1
    assert limit(Piecewise((sin(x)/x, x > 0), (2, True)), x, 0, '+') == 1
    assert limit(Piecewise((sin(x)/x, x > 0), (2, True)), x, 0, '-') == 2
    # conditions without the variable keep their case (the limit was a,
    # wrong at a = 0 where the function is 1, sympy/sympy#30249)
    assert limit(Piecewise((1, Eq(a, 0)), (sin(a*x)/x, True)), x, 0) == Piecewise((1, Eq(a, 0)), (a, True))
    assert limit(Piecewise((x, x < 1), (x**2, True)), x, 0) == 0


def test_limit_of_a_sum_whose_constant_cancels_a_value_at_the_singular_point() -> None:
    # the limit of e(t) + c at 1 from the right, with c the opposite of the value of the hypergeometric part
    # of e there plus another constant, stayed since the function has no series by derivatives at its
    # singular point (the cut of definite_integral((t*(1 - t**2)**2)**(1/4), (t, 0, 2)) at t = 1, which
    # came back unevaluated): the terms without the variable are set apart when the sum has no limit
    import mpmath
    from sympy_extras.core import Rational, pi, sqrt
    from sympy_extras.functions import gamma, hyper
    t = Symbol('t')
    e = 4*t*(t*(1 - t**2)**2)**Rational(1, 4)*hyper((Rational(-9, 8), Rational(-1, 2)), (Rational(-1, 8),), t**(-2)) \
        / (9*sqrt(1 - 1/t**2))
    value = 2*sqrt(pi)*gamma(Rational(-1, 8))/(9*gamma(Rational(3, 8)))
    other = 2*sqrt(pi)*gamma(Rational(13, 8))/(5*gamma(Rational(17, 8)))
    assert limit(e, t, 1, '+') == value
    assert limit(e + other - value, t, 1, '+') == other
    at = 1 + mpmath.mpf(10)**-10
    numeric = 4*at*(at*(1 - at**2)**2)**0.25*mpmath.hyp2f1(-1.125, -0.5, -0.125, at**-2)/(9*mpmath.sqrt(1 - 1/at**2))
    assert abs(numeric - complex(value.evalf(20))) < 1e-4
    # the value alone cancels: 0; with a factor which asks for the next term the limit stays (it was taken
    # for 0 with an order term for the rest of the function: the quotient by 1 - x tends to the derivative)
    x = Symbol('x')
    h = hyper((Rational(1, 2), Rational(1, 3)), (2,), x)
    gauss = gamma(2)*gamma(Rational(7, 6))/(gamma(Rational(3, 2))*gamma(Rational(5, 3)))
    assert limit(h - gauss, x, 1, '-') == 0
    # (a Limit until the terms after the value at 1 were known: minus the derivative at 1, not 0)
    found = limit((h - gauss)/(1 - x), x, 1, '-')
    slope = mpmath.gamma(3)*mpmath.gamma(mpmath.mpf(1)/6)/(12*mpmath.gamma(mpmath.mpf(5)/3)*mpmath.gamma(1.5))
    assert found != 0 and abs(complex(found.evalf(20)) + slope) < 1e-12


def test_scaled_bessel_helpers_of_an_order_which_tends_to_zero() -> None:
    # the helpers exp(-z)*besseli(nu, z) and exp(z)*besselk(nu, z) of the Gruntz algorithm are written with
    # the functions unless the argument is infinite: with the test of an argument which tends to 0 an order
    # tending to 0 at a fixed argument gave Subs(Derivative(besseli(xi, z), xi), xi, 0) in the series, and
    # definite_integral(exp(-k**2/(4*t))*exp(-s*t)/(2*t), (t, 0, oo)) was no longer besselk(0, k*sqrt(s))
    from sympy_extras.core import Integer, oo, pi, sqrt
    from sympy_extras.core.function import Subs
    from sympy_extras.functions import besseli, besselk, exp
    from sympy_extras.functions.special.bessel import besselis, besselks
    x = Symbol('x')
    assert limit(besselks(x, Integer(2)), x, 0) == exp(2)*besselk(0, 2)
    assert limit(besselis(x, Integer(2)), x, 0) == exp(-2)*besseli(0, 2)
    assert not besselks(x, Integer(2)).nseries(x, n=1).has(Subs)
    # at an infinite argument the expansion of the helper, at the order 0 too
    assert limit(sqrt(x)*besselks(0, x), x, oo) == sqrt(pi/2)
    assert limit(sqrt(x)*besselis(0, x), x, oo) == 1/sqrt(2*pi)


def test_next_terms_of_hypergeometric_functions_at_the_singular_point_1() -> None:
    # limit(hyper((1/2, 1/2), (1,), x) + log(1 - x)/pi, x, 1, '-') stayed (the function had its leading
    # term at 1 only, and none for the excess 0): the terms after the first are those of the expansion at 1
    # (Hyper.expansion_at_one), for a 2F1 all of them (DLMF 15.8.4, 15.8.10: the constant
    # C*(2*psi(1) - psi(a) - psi(b)) after the logarithm), for p > 2 the derivatives at 1 below the excess
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import elliptic_e, elliptic_k, gamma, hyper, log, zeta
    x = Symbol('x')
    half, third = Rational(1, 2), Rational(1, 3)
    small = mpmath.mpf(10)**-9
    found = limit(hyper((half, half), (1,), x) + log(1 - x)/pi, x, 1, '-')
    assert found == 4*log(2)/pi
    assert abs(mpmath.hyp2f1(0.5, 0.5, 1, 1 - small) + mpmath.log(small)/mpmath.pi - mpmath.log(16)/mpmath.pi) < 1e-7
    assert limit(hyper((half, half), (1,), 1 - 1/x) - log(x)/pi, x, oo) == 4*log(2)/pi
    found = limit(hyper((half, half), (1,), x**2) + log(1 - x)/pi, x, 1, '-')
    assert found == 3*log(2)/pi
    assert abs(mpmath.hyp2f1(0.5, 0.5, 1, (1 - small)**2) + mpmath.log(small)/mpmath.pi - 3*mpmath.log(2)/mpmath.pi) < 1e-7
    # the complete elliptic integrals
    assert limit(elliptic_k(x) + log(1 - x)/2, x, 1, '-') == 2*log(2)
    assert abs(mpmath.ellipk(1 - small) + mpmath.log(small)/2 - mpmath.log(4)) < 1e-7
    assert limit((elliptic_e(x) - 1)/((1 - x)*log(1 - x)), x, 1, '-') == Rational(-1, 4)
    found = limit((elliptic_e(x) - 1 + (1 - x)*log(1 - x)/4)/(1 - x), x, 1, '-')
    assert found == log(2) - Rational(1, 4)
    assert abs((mpmath.ellipe(1 - small) - 1 + small*mpmath.log(small)/4)/small - (mpmath.log(2) - 0.25)) < 1e-6
    # a positive excess: the value at 1, then minus the derivative there (excess above 1) or the power
    # (1 - x)**s. The first limit was once taken for 0, with an order term for the rest of the function
    h = hyper((third, half), (2,), x)
    gauss = gamma(2)*gamma(Rational(7, 6))/(gamma(Rational(3, 2))*gamma(Rational(5, 3)))
    # (the derivative at 1, hyper((4/3, 3/2), (3,), 1)/12, by Gauss's sum)
    slope = mpmath.gamma(3)*mpmath.gamma(mpmath.mpf(1)/6)/(12*mpmath.gamma(mpmath.mpf(5)/3)*mpmath.gamma(1.5))
    for value in (gauss, hyper((third, half), (2,), 1)):
        found = limit((h - value)/(1 - x), x, 1, '-')
        assert found != 0 and abs(complex(found.evalf(20)) + slope) < 1e-12
    with mpmath.workdps(40):
        at_one = mpmath.gamma(2)*mpmath.gamma(mpmath.mpf(7)/6)/(mpmath.gamma(mpmath.mpf(5)/3)*mpmath.gamma(1.5))
        near = (mpmath.hyp2f1(mpmath.mpf(1)/3, 0.5, 2, 1 - mpmath.mpf(10)**-30) - at_one)/mpmath.mpf(10)**-30
        assert abs(near + slope) < 1e-4
    found = limit((hyper((half, 3*half), (5*half,), x) - 3*pi/4)/sqrt(1 - x), x, 1, '-')
    assert found == -3
    assert abs((mpmath.hyp2f1(0.5, 1.5, 2.5, 1 - small) - 3*mpmath.pi/4)/mpmath.sqrt(small) + 3) < 1e-3
    assert limit((hyper((1, 1), (3,), x) - 2)/((1 - x)*log(1 - x)), x, 1, '-') == 2
    found = limit((hyper((1, 1), (3,), x) - 2 - 2*(1 - x)*log(1 - x))/(1 - x), x, 1, '-')
    assert found == 2
    assert abs((mpmath.hyp2f1(1, 1, 3, 1 - small) - 2 - 2*small*mpmath.log(small))/small - 2) < 1e-6
    # a negative excess: the terms after the power
    assert limit(hyper((1, 1), (3*half,), x) - pi/(2*sqrt(1 - x)), x, 1, '-') == -1
    assert abs(mpmath.hyp2f1(1, 1, 1.5, 1 - small) - mpmath.pi/(2*mpmath.sqrt(small)) + 1) < 1e-3
    found = limit(hyper((half, 3*half), (1,), x) - 2/(pi*(1 - x)) + log(1 - x)/(2*pi), x, 1, '-')
    assert found == (2*log(2) - half)/pi
    with mpmath.workdps(40):
        near = mpmath.hyp2f1(0.5, 1.5, 1, 1 - small) - 2/(mpmath.pi*small) + mpmath.log(small)/(2*mpmath.pi)
        assert abs(near - (2*mpmath.log(2) - 0.5)/mpmath.pi) < 1e-6
    # p > 2: the derivative at 1, the power of the excess, the constant of a 3F2 of the excess 0 (Buehring)
    f = hyper((1, 1, 1, 1), (2, 2, 2), x)
    found = limit((f - hyper((1, 1, 1, 1), (2, 2, 2), 1))/(1 - x), x, 1, '-')
    # (the function is polylog(3, x)/x)
    assert abs(complex(found.evalf(20)) - (mpmath.zeta(3) - mpmath.pi**2/6)) < 1e-12
    assert abs((mpmath.polylog(3, 1 - small)/(1 - small) - mpmath.zeta(3))/small - (mpmath.zeta(3) - mpmath.pi**2/6)) < 1e-6
    assert limit((f - hyper((1, 1, 1, 1), (2, 2, 2), 1))/(1 - x)**2, x, 1, '-') == -oo
    g = hyper((third, half, 1), (Rational(5, 4), 2), x)
    assert limit((g - hyper((third, half, 1), (Rational(5, 4), 2), 1))/(1 - x)**Rational(5, 12), x, 1, '-') == 0
    a, b = (Integer(2), third, Rational(5, 4)), (3*half, Rational(25, 12))
    quotient = gamma(b[0])*gamma(b[1])/(gamma(a[0])*gamma(a[1])*gamma(a[2]))
    found = limit(hyper(a, b, x) + quotient*log(1 - x), x, 1, '-')
    assert not isinstance(found, Limit)
    at = mpmath.mpf(10)**-3
    near = mpmath.hyper([2, mpmath.mpf(1)/3, 1.25], [1.5, mpmath.mpf(25)/12], 1 - at) \
        + mpmath.mpf(str(quotient.evalf(20)))*mpmath.log(at)
    assert abs(complex(found.evalf(20)) - near) < 5e-3
    # the term of (1 - x) of a 3F2 of the excess 1 (it was not known, and these limits stayed: every term
    # of a 3F2 comes from the differential equation at 1 now); polylog(2, x)/x
    assert limit((hyper((1, 1, 1), (2, 2), x) - pi**2/6)/(1 - x), x, 1, '-') == -oo
    found = limit((hyper((1, 1, 1), (2, 2), x) - pi**2/6 - (1 - x)*log(1 - x))/(1 - x), x, 1, '-')
    assert found == pi**2/6 - 1
    near = (mpmath.polylog(2, 1 - small)/(1 - small) - mpmath.pi**2/6 - small*mpmath.log(small))/small
    assert abs(near - (mpmath.pi**2/6 - 1)) < 1e-6
    # (a 3F2 of the excess 0 beyond its constant, with parameters which are not integers)
    a3, b3 = (half, half, Integer(1)), (Integer(1), Integer(1))
    found = limit((hyper(a3, b3, x) + log(1 - x)/pi - 4*log(2)/pi)/((1 - x)*log(1 - x)), x, 1, '-')
    assert found == -1/(4*pi)
    # the constant of a 4F3 of the excess 0 (the limit stayed: the constant was not known), the series of
    # the gamma quotients less their equivalents 1/n, which evaluates by its expansion in 1/n
    c = hyper((1, 1, 1, 1), (Rational(4, 3), Rational(4, 3), Rational(4, 3)), x)
    found = limit(c + gamma(Rational(4, 3))**3*log(1 - x), x, 1, '-')
    assert not isinstance(found, Limit)
    assert abs(complex(found.evalf(30)) - 0.45155139296346349230) < 1e-14
    with mpmath.workdps(30):
        tiny = mpmath.mpf(10)**-9
        near = mpmath.hyper([1, 1, 1, 1], [mpmath.mpf(4)/3]*3, 1 - tiny) + mpmath.gamma(mpmath.mpf(4)/3)**3*mpmath.log(tiny)
        assert abs(near - mpmath.mpf('0.45155139296346349230')) < 1e-7
    found = limit((hyper((1, 1, 1, 1), (2, 2, 2), x) - hyper((1, 1, 1, 1), (2, 2, 2), 1)
                   - (1 - x)*(zeta(3) - pi**2/6) + (1 - x)**2*log(1 - x)/2)/(1 - x)**2, x, 1, '-')
    assert abs(complex(found.evalf(30)) - complex(mpmath.zeta(3) + 0.75 - mpmath.pi**2/4)) < 1e-14
    # (and a 3F2 with equal parameters, whose constant is pi/16*hyper((1, 1, 3/2, 3/2), (2, 2, 2), 1))
    found = limit(hyper((1, 1, 1), (3*half, 3*half), x) + pi*log(1 - x)/4, x, 1, '-')
    assert abs(complex(found.evalf(20)) - 0.34565490194916410039) < 1e-12
    assert abs(mpmath.hyper([1, 1, 1], [1.5, 1.5], 1 - at) + mpmath.pi/4*mpmath.log(at) - 0.3456549019491641) < 5e-3


def test_hypergeometric_functions_on_the_cut_beyond_1() -> None:
    # limit(hyper((1, 1, 1), (2, 2), x), x, 1, '+') stayed after 3 s of numerical comparisons with a closed
    # form: the expansion at 1 in powers and logarithms of 1 - x holds on the cut with their principal values
    # (the function there is the limit from below the cut, as for mpmath and SymPy)
    import mpmath
    from sympy_extras.core import I, Rational, pi, sqrt
    from sympy_extras.functions import gamma, hyper, log, zeta
    x = Symbol('x')
    half, third = Rational(1, 2), Rational(1, 3)
    small = mpmath.mpf(10)**-9
    assert limit(hyper((1, 1, 1), (2, 2), x), x, 1, '+') == pi**2/6
    # (polylog(2, x)/x)
    assert abs(mpmath.polylog(2, 1 + small)/(1 + small) - mpmath.pi**2/6) < 1e-6
    assert limit(hyper((1, 1, 1, 1), (2, 2, 2), x), x, 1, '+') == zeta(3)
    found = limit(hyper((third, Rational(1, 4)), (1,), x), x, 1, '+')
    assert abs(complex(found.evalf(20)) - complex(mpmath.hyp2f1(mpmath.mpf(1)/3, 0.25, 1, 1 + small))) < 1e-3
    # the side of the cut shows in the terms after the first
    found = limit(hyper((half, half), (1,), x) + log(x - 1)/pi, x, 1, '+')
    assert (found - (4*log(2)/pi - I)).expand() == 0
    near = mpmath.hyp2f1(0.5, 0.5, 1, 1 + small) + mpmath.log(small)/mpmath.pi
    assert abs(near - (mpmath.log(16)/mpmath.pi - 1j)) < 1e-6
    assert abs(near - mpmath.hyp2f1(0.5, 0.5, 1, mpmath.mpc(1 + small, -mpmath.mpf(10)**-30)) - mpmath.log(small)/mpmath.pi) < 1e-12
    assert limit(sqrt(x - 1)*hyper((1, 1), (3*half,), x), x, 1, '+') == -I*pi/2
    assert abs(mpmath.sqrt(small)*mpmath.hyp2f1(1, 1, 1.5, 1 + small) + 1j*mpmath.pi/2) < 1e-3
    h = hyper((third, half), (1,), x)
    found = limit((h - hyper((third, half), (1,), 1))/(x - 1)**Rational(1, 6), x, 1, '+')
    expected = mpmath.exp(1j*mpmath.pi/6)*mpmath.gamma(-mpmath.mpf(1)/6)/(mpmath.sqrt(mpmath.pi)*mpmath.gamma(mpmath.mpf(1)/3))
    assert abs(complex(found.evalf(20)) - expected) < 1e-12
    near = (mpmath.hyp2f1(mpmath.mpf(1)/3, 0.5, 1, 1 + small) - mpmath.hyp2f1(mpmath.mpf(1)/3, 0.5, 1, 1))/small**(mpmath.mpf(1)/6)
    assert abs(near - expected) < 1e-3
    found = limit((hyper((third, half), (2,), x) - hyper((third, half), (2,), 1))/(1 - x), x, 1, '+')
    assert found == -2*gamma(Rational(7, 6))/(sqrt(pi)*gamma(Rational(5, 3)))


def _swings(e: Expr) -> tuple[Expr, Expr]:
    """The ends of a positive number times an ``AccumBounds``."""
    from sympy_extras.core.accumbounds import AccumBounds
    from sympy_extras.core.mul import Mul, mul
    bounds = [f for f in Mul.make_args(e) if isinstance(f, AccumBounds)]
    assert len(bounds) == 1
    factor = mul(*[f for f in Mul.make_args(e) if not isinstance(f, AccumBounds)])
    assert factor.is_positive is True
    return factor*bounds[0].min, factor*bounds[0].max


def test_hypergeometric_functions_with_waves_at_minus_infinity() -> None:
    # limit(hyper((1,), (1/2, 3/2), -x), x, oo) stayed: for p = q - 1 the waves t**(nu/2)*cos(2*sqrt(t) + ...)
    # of the exponential part lead (nu/2 = -1/4 against 1/t of the algebraic part) and the function had no
    # equivalent. It is its waves plus terms of a lower order than their envelope
    # (Hyper.wave_at_minus_infinity; DLMF 16.11.8, 16.11.9)
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.core.accumbounds import AccumBounds, accum_bounds
    from sympy_extras.functions import cos, exp, gamma, hyper
    from sympy_extras.functions.special.hyper import Hyper
    x = Symbol('x')
    half, third, quarter = Rational(1, 2), Rational(1, 3), Rational(1, 4)
    f = hyper((1,), (half, 3*half), -x)
    assert limit(f, x, oo) == 0
    assert limit(x**Rational(1, 8)*f, x, oo) == 0 and limit(f + 1/x, x, oo) == 0 and limit(hyper((1,), (half, 3*half), -x**2), x, oo) == 0
    for at in (mpmath.mpf(10)**4, mpmath.mpf(10)**6, mpmath.mpf(10)**8):
        # (the envelope is sqrt(pi)/(2*t**(1/4)))
        assert abs(mpmath.hyper([1], [0.5, 1.5], -at)) < 0.9/at**0.25
    assert _swings(limit(x**quarter*f, x, oo)) == (-sqrt(pi)/2, sqrt(pi)/2)
    assert _swings(limit(sqrt(x)*f**2, x, oo)) == (0, pi/4)
    assert limit(x*f, x, oo) == accum_bounds(-oo, oo)
    # the Bessel functions: 0F1
    assert limit(hyper((), (Rational(7, 3),), -x), x, oo) == 0
    assert limit(hyper((), (half,), -x), x, oo) == accum_bounds(-1, 1)
    assert limit(hyper((), (quarter,), -x), x, oo) == accum_bounds(-oo, oo)
    # waves and algebraic part of one order: gamma(3/4)/gamma(1/4)*(1 + sin(2*sqrt(x) + pi/4))
    found = limit(x**quarter*hyper((quarter,), (half, 3*quarter), -x), x, oo)
    assert _swings(found) == (0, 2*gamma(3*quarter)/gamma(quarter))
    # p < q - 1: the waves grow
    assert limit(hyper((), (1, 1), -x), x, oo) == accum_bounds(-oo, oo)
    assert limit(exp(-2*x**third)*hyper((), (1, 1), -x), x, oo) == 0
    assert abs(mpmath.exp(-2*mpmath.mpf(10)**2)*mpmath.hyper([], [1, 1], -mpmath.mpf(10)**6)) < 1e-20
    # a factor which is not bounded on bounded ranges could cancel the wave and not the rest: no limit
    assert isinstance(limit(f/cos(2*sqrt(x) - pi/4), x, oo), Limit)
    # the waves themselves, against the function far away, in units of the envelope
    t = Symbol('t', positive=True)
    for ap, bq, kappa in (((Integer(1),), (half, 3*half), 2), ((Integer(2),), (third, half), 2), ((), (Rational(7, 3),), 2),
                          ((quarter,), (half, 3*quarter), 2), ((), (Integer(1), Integer(1)), 3),
                          ((half,), (third, Integer(1), Rational(5, 4)), 3)):
        wave = Hyper(ap, bq, -t).wave_at_minus_infinity(t)
        assert wave is not None
        nu = float(sum(ap, Integer(0)) - sum(bq, Integer(0))) + (kappa - 1)/2
        at = mpmath.mpf(10)**5 if kappa == 2 else mpmath.mpf(10)**4
        value = mpmath.hyper([mpmath.mpf(a.p)/a.q for a in ap if isinstance(a, Rational)],
                             [mpmath.mpf(b.p)/b.q for b in bq if isinstance(b, Rational)], -at)
        envelope = at**(nu/kappa)*mpmath.exp(kappa*at**(mpmath.mpf(1)/kappa)*mpmath.cos(mpmath.pi/kappa))
        approximation = mpmath.mpf(str(as_expr(wave.subs(t, Integer(int(at)))).evalf(30)))
        assert abs(value - approximation) < 0.02*envelope, (ap, bq)
    # where the algebraic part leads there is no wave (and the equivalent is as before)
    assert Hyper((third,), (5*quarter, 2), -t).wave_at_minus_infinity(t) is None
    assert Hyper((1, 2), (5*half,), -t).wave_at_minus_infinity(t) is None
    assert isinstance(limit(hyper((), (half,), -x), x, oo), AccumBounds)


def test_unbounded_oscillations() -> None:
    # limit(x*cos(x), x, oo) was oo*sign(AccumBounds(-1, 1)) (SymPy 1.14 too), limit(x*(cos(x) + 2), x, oo)
    # was oo*sign(AccumBounds(1, 3)): the set of the accumulation points, or the infinity
    from sympy_extras.core import oo, sqrt
    from sympy_extras.core.accumbounds import accum_bounds
    from sympy_extras.functions import cos, exp, sin
    x = Symbol('x')
    assert limit(x*cos(x), x, oo) == accum_bounds(-oo, oo) and limit(x*cos(sqrt(x)), x, oo) == accum_bounds(-oo, oo)
    assert limit(exp(x)*cos(x), x, oo) == accum_bounds(-oo, oo)
    assert limit(x*(cos(x) + 2), x, oo) == oo and limit(-x*(cos(x) + 2), x, oo) == -oo
    assert limit(x**2*sin(x)**2, x, oo) == accum_bounds(0, oo)
    assert limit(cos(x)/x, x, oo) == 0 and limit(cos(x), x, oo) == accum_bounds(-1, 1)


def test_kummer_function_with_its_parameter_and_argument_moving() -> None:
    # limit(hyper((1,), (x,), x), x, oo) stayed: hyper((1,), (b,), w) is (b - 1)*exp(w)*w**(1 - b)*
    # lowergamma(b - 1, w), and the regularised incomplete gamma functions of two arguments which tend to
    # infinity tend to the normal distribution function at the limit of (w - a)/sqrt(a) (the central limit
    # theorem; DLMF 8.12). The function is equivalent to sqrt(pi*x/2)
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import erf, exp, gamma, hyper, lowergamma, uppergamma
    x = Symbol('x')
    half = Rational(1, 2)
    assert limit(hyper((1,), (x,), x), x, oo) == oo
    assert limit(hyper((1,), (x,), x)/sqrt(x), x, oo) == sqrt(pi/2)
    assert limit(hyper((1,), (x + 1,), x)/sqrt(x), x, oo) == sqrt(pi/2)
    assert limit(hyper((1,), (2*x,), 2*x)/sqrt(x), x, oo) == sqrt(pi)
    for at in (mpmath.mpf(10)**3, mpmath.mpf(10)**4):
        # (the next term is 4/3)
        assert abs(mpmath.hyp1f1(1, at, at)/mpmath.sqrt(at) - mpmath.sqrt(mpmath.pi/2)) < 1.4/mpmath.sqrt(at)
    found = limit(hyper((1,), (x,), x + sqrt(x))/sqrt(x), x, oo)
    expected = mpmath.sqrt(2*mpmath.pi)*mpmath.exp(0.5)*(1 + mpmath.erf(mpmath.sqrt(0.5)))/2
    assert abs(complex(found.evalf(20)) - expected) < 1e-12
    errors = [abs(mpmath.hyp1f1(1, at, at + mpmath.sqrt(at))/mpmath.sqrt(at) - expected)
              for at in (mpmath.mpf(10)**2, mpmath.mpf(10)**4)]
    assert errors[1] < 0.05 and errors[1] < errors[0]/5
    assert limit(exp(-x)*hyper((1,), (x,), 2*x), x, oo) == 0
    # (the argument far below the parameter: the confluent limit, as before)
    assert limit(hyper((1,), (2*x,), x), x, oo) == 2
    # the incomplete gamma functions themselves (NotImplementedError before: no mrv set)
    assert limit(lowergamma(x, x)/gamma(x), x, oo) == half and limit(uppergamma(x, x)/gamma(x), x, oo) == half
    assert abs(mpmath.gammainc(10**6, 0, 10**6, regularized=True) - 0.5) < 1e-3
    assert limit(uppergamma(x, x + sqrt(x))/gamma(x), x, oo) == (1 - erf(sqrt(2)/2))/2
    assert abs(mpmath.gammainc(10**6, 10**6 + 10**3, mpmath.inf, regularized=True) - (1 - mpmath.erf(mpmath.sqrt(0.5)))/2) < 1e-3
    assert limit(lowergamma(x, 2*x)/gamma(x), x, oo) == 1
    # another upper parameter stayed, limit(hyper((2,), (x,), x), x, oo): a positive integer one by the
    # relation between three functions contiguous in it, n*M(n + 1) = (2*n - b + w)*M(n) + (b - n)*M(n - 1)
    assert limit(hyper((2,), (x,), x), x, oo) == oo and limit(hyper((2,), (x,), x)/x, x, oo) == 1
    assert limit(hyper((3,), (x,), x)/x**(3*half), x, oo) == sqrt(2*pi)/4
    assert limit(hyper((3,), (2*x,), x), x, oo) == 8
    for at in (mpmath.mpf(10)**3, mpmath.mpf(10)**4):
        assert abs(mpmath.hyp1f1(2, at, at)/at - 1) < 3/mpmath.sqrt(at)
        assert abs(mpmath.hyp1f1(3, at, at)/at**1.5 - mpmath.sqrt(2*mpmath.pi)/4) < 3/mpmath.sqrt(at)
        assert abs(mpmath.hyp1f1(3, 2*at, at) - 8) < 30/at
    # the tails: uppergamma(x, 2*x)/gamma(x) raised NotImplementedError (its limit is 0, and the function
    # is equivalent to w**a*exp(-w)/(w - a), the integral of exp(-(w - a)*t): DLMF 8.11.6, 8.11.7)
    assert limit(uppergamma(x, 2*x)/gamma(x), x, oo) == 0 and limit(lowergamma(x, x/2)/gamma(x), x, oo) == 0
    assert limit(uppergamma(x, x/2)/gamma(x), x, oo) == 1
    assert limit(uppergamma(x, 2*x)*x*exp(2*x)/(2*x)**x, x, oo) == 1
    assert limit(lowergamma(x, x/2)*x*exp(x/2)/(x/2)**x, x, oo) == 2
    assert limit(uppergamma(x, 3*x)*exp(3*x)/(3*x)**x, x, oo) == 0
    # (the argument next to the parameter, (w - a)/sqrt(a) still infinite)
    near = x - x**Rational(3, 4)
    assert limit(lowergamma(x, near)*exp(near)*x**Rational(3, 4)/near**x, x, oo) == 1
    for at in (mpmath.mpf(10)**3, mpmath.mpf(10)**5):
        with mpmath.workdps(30):
            assert abs(mpmath.gammainc(at, 2*at, mpmath.inf)*at*mpmath.exp(2*at)/(2*at)**at - 1) < 3/at
            assert abs(mpmath.gammainc(at, 0, at/2)*at*mpmath.exp(at/2)/(at/2)**at - 2) < 5/at
            below = at - at**0.75
            assert abs(mpmath.gammainc(at, 0, below)*mpmath.exp(below)*at**0.75/below**at - 1) < 2/at**0.25
    # (the argument below the parameter: hyper((1,), (a + 1,), w) is equivalent to a/(a - w))
    assert limit(hyper((1,), (x,), x - x**Rational(3, 4))/x**Rational(1, 4), x, oo) == 1
    assert abs(mpmath.hyp1f1(1, 10**4, 10**4 - 10**3)/10 - 1) < 0.02


def test_ei_of_a_real_multiple_of_the_variable_at_zero() -> None:
    # the bug: limit(Ei(a*x) - log(x), x, 0, '+') was EulerGamma + log(a)
    # for a real a, right for a > 0 only (Ei is real on both half-lines,
    # EulerGamma + log(Abs(a*x)) + ...; SymPy 1.14 has the same), so that
    # Integral((exp(a*x) - 1)/x, (x, 0, 1)) came out as Ei(a) - log(a) -
    # EulerGamma, off by I*pi for a < 0
    from sympy_extras.core import EulerGamma, I, Integer, pi
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import exp, log
    from sympy_extras.functions.elementary.complexes import abs_ as Abs
    from sympy_extras.functions.special.error_functions import Ei
    x = Symbol('x')
    a = Symbol('a', real=True)
    q = Symbol('q', positive=True)
    m = Symbol('m', negative=True)
    assert limit(Ei(a * x) - log(x), x, 0, '+') == log(Abs(a)) + EulerGamma
    assert limit(Ei(q * x) - log(x), x, 0, '+') == log(q) + EulerGamma
    assert limit(Ei(m * x) - log(x), x, 0, '+') == log(m) + EulerGamma - I * pi
    # with other terms, through the series
    assert limit(Ei(a * x) - log(x) + (1 - exp(a * x)) / x, x, 0, '+') == log(Abs(a)) + EulerGamma - a
    assert Ei(a * x).series(x, 0, 2).removeO() == EulerGamma + log(Abs(a)) + log(x) + a * x
    # on the negative side of x the logarithm of x has its I*pi (SymPy:
    # EulerGamma + 2*I*pi for limit(Ei(-x) - log(-x), x, 0, '-'))
    assert limit(Ei(a * x) - log(-x), x, 0, '-') == log(Abs(a)) + EulerGamma
    assert limit(Ei(q * x) - log(-x), x, 0, '-') == log(q) + EulerGamma
    assert limit(Ei(-x) - log(-x), x, 0, '-') == EulerGamma
    assert limit(Ei(a * x**2) - 2 * log(-x), x, 0, '-') == log(Abs(a)) + EulerGamma
    # against the function near 0 on both sides of a = 0
    for value in (Integer(-2), Integer(3)):
        found = numeric_value(limit(Ei(a * x) - log(x), x, 0, '+').subs(a, value), 30)
        near = numeric_value(Ei(value / Integer(10)**6) + 6 * log(Integer(10)), 30)
        assert found is not None and near is not None and abs(complex(found) - complex(near)) < 1e-4


def test_no_retry_where_no_variable_helps() -> None:
    # a limit which is not found was searched three times (again in the distance from the point, again term
    # by term): not when the expression has an undefined function, an unevaluated derivative or sum of
    # the variable, or an infinity, which stop the search whatever the variable
    from sympy_extras.core import E, Function, Rational, oo, pi, sqrt
    from sympy_extras.core.function import Derivative
    from sympy_extras.core.limits import _no_series_whatever_the_variable
    from sympy_extras.functions import hyper, log, sin
    x, y = Symbol('x'), Symbol('y')
    f = Function('f')
    assert _no_series_whatever_the_variable(f(x) + sin(x)/x, x)
    assert _no_series_whatever_the_variable(Derivative(f(x), x)*x, x) and _no_series_whatever_the_variable(oo*x, x)
    assert not _no_series_whatever_the_variable(f(y) + sin(x)/x, x)
    assert not _no_series_whatever_the_variable((1 - x)**Rational(5, 12)*log(1 - x), x)
    assert isinstance(limit(f(x) + sin(x)/x, x, 0), Limit)
    assert isinstance(limit(sqrt(1 - x)*f(x) + f(x)*log(1 - x), x, 1, '-'), Limit)
    # (an undefined function of another symbol is a constant, and the retries still find these)
    assert limit(f(y) + sin(x)/x, x, 0) == f(y) + 1
    third, half = Rational(1, 3), Rational(1, 2)
    g = hyper((third, half, 1), (Rational(5, 4), 2), x)
    assert limit((g - hyper((third, half, 1), (Rational(5, 4), 2), 1))/(1 - x)**Rational(5, 12), x, 1, '-') == 0
    # (hyper((1,), (2,), 1) is E - 1)
    assert limit(1 - hyper((1,), (2*x,), x)/2 + pi*(1 - x)**half, x, 1, '-') == 3*half - E/2


def test_polylog_and_lerchphi_where_the_series_diverges_at_one() -> None:
    # limit(polylog(1/2, x), x, 1, '-') was zeta(1/2) = -1.46 (the value of the node at 1), and zeta(a) for a
    # symbol a: the series sum(x**n/n**s) converges at 1 for re(s) > 1 only, the function grows like
    # gamma(1 - s)*(1 - x)**(s - 1) for s < 1 and like -log(1 - x) at s = 1
    import mpmath
    from sympy_extras.core import EulerGamma, Rational, oo, pi, sqrt
    from sympy_extras.core.coreerrors import UnknownSignError
    from sympy_extras.functions import digamma, lerchphi, log, polylog, zeta
    from sympy_extras.functions.special.zeta_functions import stieltjes
    from sympy.testing.pytest import raises
    x, a = Symbol('x'), Symbol('a')
    q = Symbol('q', positive=True)
    half = Rational(1, 2)
    assert limit(polylog(half, x), x, 1, '-') == oo and limit(polylog(-half, x), x, 1, '-') == oo
    assert limit(polylog(1, x), x, 1, '-') == oo
    assert limit(polylog(Rational(3, 2), x), x, 1, '-') == zeta(Rational(3, 2))
    assert limit(polylog(2, x), x, 1, '-') == pi**2/6
    assert limit(polylog(q + 1, x), x, 1, '-') == zeta(q + 1) and limit(polylog(1 - q, x), x, 1, '-') == oo
    # (the sign of re(a) - 1 decides: asked for, as for x**a at 0)
    raises(UnknownSignError, lambda: limit(polylog(a, x), x, 1, '-'))
    raises(UnknownSignError, lambda: limit(lerchphi(x, a, 2), x, 1, '-'))
    # the next terms
    assert limit(polylog(half, x)*sqrt(1 - x), x, 1, '-') == sqrt(pi)
    assert limit(polylog(half, x) - sqrt(pi)/sqrt(1 - x), x, 1, '-') == zeta(half)
    assert limit(polylog(Rational(-5, 2), x)*(1 - x)**Rational(7, 2), x, 1, '-') == 15*sqrt(pi)/8
    assert limit(polylog(-3, x)*(1 - x)**4, x, 1, '-') == 6
    assert limit(polylog(1, x) + log(1 - x), x, 1, '-') == 0 and limit(polylog(1, x)/log(1 - x), x, 1, '-') == -1
    assert limit((polylog(Rational(3, 2), x) - zeta(Rational(3, 2)))/sqrt(1 - x), x, 1, '-') == -2*sqrt(pi)
    assert limit((polylog(2, x) - pi**2/6)/((1 - x)*log(1 - x)), x, 1, '-') == 1
    assert limit((polylog(3, x) - zeta(3))/(1 - x), x, 1, '-') == -pi**2/6
    assert limit(x*polylog(half, 1 - x**2), x, 0, '+') == sqrt(pi)
    small = mpmath.mpf(10)**-8
    assert abs(mpmath.polylog(0.5, 1 - small)*mpmath.sqrt(small) - mpmath.sqrt(mpmath.pi)) < 1e-3
    assert abs(mpmath.polylog(0.5, 1 - small) - mpmath.sqrt(mpmath.pi/small) - mpmath.zeta(0.5)) < 1e-3
    assert abs(mpmath.polylog(-2.5, 1 - small)*small**3.5 - 15*mpmath.sqrt(mpmath.pi)/8) < 1e-3
    assert abs((mpmath.polylog(1.5, 1 - small) - mpmath.zeta(1.5))/mpmath.sqrt(small) + 2*mpmath.sqrt(mpmath.pi)) < 1e-3
    assert abs((mpmath.polylog(3, 1 - small) - mpmath.zeta(3))/small + mpmath.pi**2/6) < 1e-5
    # lerchphi(x, s, a) stayed lerchphi(1, s, a), whatever s
    assert limit(lerchphi(x, half, 2), x, 1, '-') == oo and limit(lerchphi(x, 2, 2), x, 1, '-') == pi**2/6 - 1
    assert limit(lerchphi(x, 3, half), x, 1, '-') == zeta(3, half)
    assert limit(lerchphi(x, half, 2)*sqrt(1 - x), x, 1, '-') == sqrt(pi)
    assert limit(lerchphi(x, 1, 2)/log(1 - x), x, 1, '-') == -1
    assert abs(mpmath.lerchphi(1 - small, 0.5, 2)*mpmath.sqrt(small) - mpmath.sqrt(mpmath.pi)) < 1e-3
    assert abs(mpmath.lerchphi(1 - small, 1, 2)/mpmath.log(small) + 1) < 0.1
    # zeta at its pole: zoo from either side before, and the products with x - 1 were not found
    assert limit(zeta(x), x, 1, '+') == oo and limit(zeta(x), x, 1, '-') == -oo and limit(zeta(x), x, 1, '+-') == zoo
    assert limit((x - 1)*zeta(x), x, 1, '+') == 1 and limit((x - 1)*zeta(x, 2), x, 1, '+') == 1
    assert limit(zeta(x) - 1/(x - 1), x, 1, '+') == EulerGamma
    assert limit((zeta(x) - 1/(x - 1) - EulerGamma)/(x - 1), x, 1, '-') == -stieltjes(1)
    difference = limit(zeta(x, Rational(1, 3)) - 1/(x - 1), x, 1, '-') + digamma(Rational(1, 3))
    assert abs(complex(difference.evalf(20))) < 1e-15
    assert limit((1 - 2**(1 - x))*zeta(x), x, 1, '+') == log(2)
    assert abs(mpmath.zeta(1 + mpmath.mpf(2)**-10) - 2**10 - mpmath.euler) < 1e-3
    assert limit(zeta(x), x, 2, '+') == pi**2/6 and limit(zeta(x), x, oo) == 1


def test_kummer_function_with_a_noninteger_upper_parameter_and_both_arguments_moving() -> None:
    # limit(hyper((1/3,), (x,), x), x, oo) stayed a Limit (the upper parameters which are positive integers
    # went by the incomplete gamma function): Laplace's method on Euler's integral, in the three positions of
    # the maximum (the limit sigma of (w - b)/sqrt(b) is -oo, finite, +oo); against mpmath.hyp1f1
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import exp, gamma, hyper, log
    x = Symbol('x')
    third, sixth = Rational(1, 3), Rational(1, 6)
    a = mpmath.mpf(1)/3

    def kummer(top: mpmath.mpf, bottom: mpmath.mpf, argument: mpmath.mpf) -> mpmath.mpf:
        return mpmath.hyp1f1(top, bottom, argument, maxterms=10**6)

    def close(found: Expr, values: list[mpmath.mpf]) -> bool:
        # the values at x = 100, 400, 1600, 6400 approach the limit (the error is of the order 1/sqrt(x))
        exact = mpmath.mpf(str(found.evalf(20)))
        errors = [abs(value - exact) for value in values]
        return all(later < earlier for earlier, later in zip(errors, errors[1:])) and errors[-1] < 0.05*abs(exact)

    points = [mpmath.mpf(v) for v in (100, 400, 1600, 6400)]
    assert limit(hyper((third,), (x,), x), x, oo) == oo
    found = limit(hyper((third,), (x,), x)/x**sixth, x, oo)
    assert found == 2**sixth*gamma(sixth)/(2*gamma(third))
    assert close(found, [kummer(a, v, v)/v**(mpmath.mpf(1)/6) for v in points])
    assert limit(hyper((third,), (x + 1,), x)/x**sixth, x, oo) == found
    # sigma = -oo: (b/(b - w))**a
    assert limit(hyper((third,), (2*x,), x), x, oo) == 2**third
    assert close(2**third, [kummer(a, 2*v, v) for v in points])
    assert limit(hyper((third,), (x,), x - x**Rational(3, 4))/x**Rational(1, 12), x, oo) == 1
    assert abs(kummer(a, points[-1], points[-1] - points[-1]**0.75)/points[-1]**(mpmath.mpf(1)/12) - 1) < 0.01
    # sigma = +oo: the maximum inside
    found = limit(hyper((third,), (x,), 2*x)*exp(-x*(1 - log(2)))*x**sixth, x, oo)
    assert found == 2*sqrt(2)*sqrt(pi)/gamma(third)
    assert close(found, [kummer(a, v, 2*v)*mpmath.exp(-v*(1 - mpmath.log(2)))*v**(mpmath.mpf(1)/6) for v in points])
    # sigma finite and not 0, on both sides
    for shift in (1, -2):
        found = limit(hyper((Rational(5, 2),), (x,), x + shift*sqrt(x))/x**Rational(5, 4), x, oo)
        assert not isinstance(found, Limit) and not found.has(x)
        assert close(found, [kummer(mpmath.mpf(5)/2, v, v + shift*mpmath.sqrt(v))/v**1.25 for v in points])
    # (a negative upper parameter which is not an integer: see the test below)
    assert limit(hyper((-third,), (x,), x), x, oo) == 0


def test_a_sum_which_vanishes_identically_is_not_expanded() -> None:
    # limit(x*hyper((1/2, 1), (3/2,), x**2) - log((x + 1)/(1 - x))/2, x, 1, '-') took 6 s: the sum is atanh(x)
    # minus itself, and its leading term was looked for in seven expansions (to the orders 2, ..., 65) before
    # it was taken for 0. The closed form is proved to vanish next to the point (the structure theorem)
    from sympy_extras._timeout import clock
    from sympy_extras.core import Rational, oo
    from sympy_extras.core.limits import _vanishes_on_the_way
    from sympy_extras.functions import atanh, cosh, exp, hyper, log, sinh
    x = Symbol('x')
    e = x*hyper((Rational(1, 2), 1), (Rational(3, 2),), x**2) - log((x + 1)/(1 - x))/2
    assert _vanishes_on_the_way(e, x, Integer(1), '-')
    started = clock()
    assert limit(e, x, 1, '-') == 0
    assert clock() - started < 3
    assert _vanishes_on_the_way(atanh(x) - log((x + 1)/(1 - x))/2, x, Integer(1), '-')
    assert _vanishes_on_the_way(cosh(x)**2 - sinh(x)**2 - 1 + exp(-x) - 1/exp(x), x, oo, '-')
    # (not on the other side of the point, where the two functions differ by I*pi, nor a sum which is only
    # small, nor one which is not 0: these go the usual way)
    assert not _vanishes_on_the_way(atanh(x) - log((x + 1)/(1 - x))/2, x, Integer(1), '+')
    assert not _vanishes_on_the_way(exp(-1/(1 - x)**2) + x - x, x, Integer(1), '-')
    assert not _vanishes_on_the_way(exp(-1/(1 - x)**2) + exp(-2/(1 - x)**2), x, Integer(1), '-')
    assert not _vanishes_on_the_way(atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**70, x, Integer(1), '-')
    assert limit(atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**3, x, 1, '-') == 0
    assert limit((atanh(x) - log((x + 1)/(1 - x))/2 + (1 - x)**3)/(1 - x)**3, x, 1, '-') == 1


def test_tail_of_a_regularised_incomplete_gamma_function_is_fast() -> None:
    # limit(lowergamma(x, x - x**(3/4))/gamma(x), x, oo) took 12 s: the tail w**a*exp(-w)/(a - w) was compared
    # with gamma(x) by Gruntz's algorithm. In an expression with gamma functions the tail is gamma(a) times an
    # exp-log function (Stirling's formula), and gamma(a) cancels
    import mpmath
    from sympy_extras._timeout import clock
    from sympy_extras.core import E, Rational, oo, pi, sqrt
    from sympy_extras.functions import exp, gamma, log, lowergamma, uppergamma
    x = Symbol('x')
    quarter = Rational(1, 4)
    started = clock()
    assert limit(lowergamma(x, x - x**(3*quarter))/gamma(x), x, oo) == 0
    assert clock() - started < 6
    assert limit(uppergamma(x, x + x**(3*quarter))/gamma(x), x, oo) == 0
    assert limit(lowergamma(x, x - x**(3*quarter)), x, oo) == oo
    # the rate: against mpmath's regularised function
    found = limit(x**quarter*exp(x**quarter/3 + sqrt(x)/2)*lowergamma(x, x - x**(3*quarter))/gamma(x), x, oo)
    assert found == sqrt(2)*E**(-quarter)/(2*sqrt(pi))
    v = mpmath.mpf(10)**8
    near = v**0.25*mpmath.exp(v**0.25/3 + mpmath.sqrt(v)/2)*mpmath.gammainc(v, 0, v - v**0.75, regularized=True)
    assert abs(near - mpmath.mpf(str(found.evalf(20)))) < 0.01
    found = limit(sqrt(x)*exp(x*(1 - log(2)))*uppergamma(x, 2*x)/gamma(x), x, oo)
    assert found == 1/sqrt(2*pi)
    v = mpmath.mpf(4000)
    near = mpmath.sqrt(v)*mpmath.exp(v*(1 - mpmath.log(2)))*mpmath.gammainc(v, 2*v, regularized=True)
    assert abs(near - 1/mpmath.sqrt(2*mpmath.pi)) < 1e-3


def test_hurwitz_zeta_where_its_second_argument_tends_to_a_nonpositive_integer() -> None:
    # limit(zeta(2, x), x, 0, '+') stayed a Limit: zeta(s, a) = sum((a + k)**(-s), k = 0 ... n) + zeta(s, a + n
    # + 1) (DLMF 25.11.3) has the singular term (a + n)**(-s) apart where a tends to -n
    import mpmath
    from sympy_extras.core import Rational, oo, pi
    from sympy_extras.core.coreerrors import UnknownSignError
    from sympy_extras.functions import zeta
    from sympy.testing.pytest import raises
    x = Symbol('x')
    half = Rational(1, 2)
    assert limit(zeta(2, x), x, 0, '+') == oo and limit(zeta(2, x), x, 0, '-') == oo
    assert limit(zeta(3, x), x, 0, '+') == oo and limit(zeta(3, x), x, 0, '-') == -oo
    assert limit(zeta(half, x), x, 0, '+') == oo
    assert limit(x**2*zeta(2, x), x, 0, '+') == 1 and limit(x**Rational(3, 2)*zeta(Rational(3, 2), x), x, 0, '+') == 1
    assert limit(zeta(2, x) - 1/x**2, x, 0, '+') == pi**2/6
    assert limit((zeta(2, x) - 1/x**2 - pi**2/6)/x, x, 0, '+') == -2*zeta(3)
    assert limit(zeta(2, x), x, -1, '+') == oo and limit(zeta(3, x), x, -2, '-') == -oo
    assert limit(zeta(2, x) - 1/(x + 1)**2, x, -1, '+') == 1 + pi**2/6
    assert limit(zeta(2, x**2), x, 0, '+') == oo
    # no singular term for re(s) < 0, and none away from the non-positive integers
    assert limit(zeta(-half, x), x, 0, '+') == zeta(-half)
    assert limit(zeta(2, x), x, half, '+') == zeta(2, half)
    # zeta(1, a) is infinite whatever a: the position of the order with respect to 1 is asked for
    raises(UnknownSignError, lambda: limit(zeta(Symbol('s'), x), x, 0, '+'))
    mpmath.mp.dps = 50
    try:
        h = mpmath.mpf(10)**-12
        assert mpmath.zeta(2, h) > 10**23 and mpmath.zeta(2, -h) > 10**23 and mpmath.zeta(3, -h) < -10**35
        assert abs(mpmath.zeta(2, h)*h**2 - 1) < 1e-20
        assert abs(mpmath.zeta(2, h) - 1/h**2 - mpmath.pi**2/6) < 1e-11
        assert abs((mpmath.zeta(2, h) - 1/h**2 - mpmath.pi**2/6)/h + 2*mpmath.zeta(3)) < 1e-10
        assert abs(mpmath.zeta(2, -1 + h) - 1/h**2 - 1 - mpmath.pi**2/6) < 1e-11
        assert mpmath.zeta(3, -2 - h) < -10**35
        assert abs(mpmath.zeta(-0.5, h) - mpmath.zeta(-0.5)) < 1e-5
    finally:
        mpmath.mp.dps = 15


def test_kummer_function_with_a_negative_noninteger_upper_parameter_and_both_arguments_moving() -> None:
    # limit(hyper((-1/3,), (x,), x), x, oo) stayed a Limit: the three equivalents of a positive parameter are
    # analytic in it and hold for a negative one which is not an integer (the contiguous relation carries
    # them down); against mpmath.hyp1f1 at x = 100 ... 25600
    import mpmath
    from sympy_extras.core import Rational, oo, pi, sqrt
    from sympy_extras.functions import exp, gamma, hyper, log
    x = Symbol('x')
    points = [mpmath.mpf(v) for v in (100, 400, 1600, 6400, 25600)]

    def values(top: Rational, bottom: Expr, argument: Expr, norm: Expr) -> list[mpmath.mpf]:
        found: list[mpmath.mpf] = []
        for v in points:
            at = {x: Integer(int(v))}
            b, w = mpmath.mpf(str(bottom.subs(at).evalf(30))), mpmath.mpf(str(argument.subs(at).evalf(30)))
            scale = mpmath.mpf(str(norm.subs(at).evalf(30)))
            found.append(mpmath.hyp1f1(mpmath.mpf(top.p)/top.q, b, w, maxterms=10**7)/scale)
        return found

    def close(found: Expr, numbers: list[mpmath.mpf]) -> bool:
        exact = mpmath.mpf(str(found.evalf(20)))
        errors = [abs(value - exact) for value in numbers]
        return all(later < earlier for earlier, later in zip(errors, errors[1:])) and errors[-1] < 0.05*abs(exact)

    mpmath.mp.dps = 30
    try:
        for top in (Rational(-1, 3), Rational(-3, 2), Rational(-7, 4)):
            # sigma = 0 and finite
            norm = x**(top/2)
            found = limit(hyper((top,), (x,), x)/norm, x, oo)
            assert found == 2**(top/2 - 1)*gamma(top/2)/gamma(top)
            assert close(found, values(top, x, x, norm))
            assert limit(hyper((top,), (x,), x), x, oo) == 0
            assert limit(hyper((top,), (x + 1,), x)/norm, x, oo) == found
            for argument in (x + sqrt(x), x - 2*sqrt(x)):
                found = limit(hyper((top,), (x,), argument)/norm, x, oo)
                assert not isinstance(found, Limit) and close(found, values(top, x, argument, norm))
            # sigma = -oo
            assert limit(hyper((top,), (2*x,), x), x, oo) == 2**top
            assert close(2**top, values(top, 2*x, x, Integer(1)))
            # sigma = +oo: the maximum inside, with the sign of 1/gamma(a)
            beta = x - top - 1
            norm = x**top*(1 - x/(2*x))**(top - 1)*exp(2*x - beta + beta*log(beta/(2*x)))*sqrt(x)/(2*x)
            found = limit(hyper((top,), (x,), 2*x)/norm, x, oo)
            assert found == sqrt(2*pi)/gamma(top)
            assert close(found, values(top, x, 2*x, norm))
            sign = 1 if mpmath.gamma(mpmath.mpf(top.p)/top.q) > 0 else -1
            assert limit(hyper((top,), (x,), 2*x), x, oo) == sign*oo
            assert all(sign*value > 10**9 for value in values(top, x, 2*x, Integer(1)))
    finally:
        mpmath.mp.dps = 15


def test_the_sign_of_a_constant_gamma_function_of_a_negative_number() -> None:
    # limit(exp(x)*gamma(-1/3), x, oo) was oo (SymPy 1.14 too): the constant was rewritten exp(loggamma(-1/3))
    # for Gruntz's algorithm, where an exponential counts as positive; gamma(-1/3) = -4.06
    import mpmath
    from sympy_extras.core import Rational, oo
    from sympy_extras.functions import exp, gamma
    x = Symbol('x')
    third = Rational(1, 3)
    assert mpmath.gamma(-mpmath.mpf(1)/3) < -4 and mpmath.gamma(-mpmath.mpf(4)/3) > 3
    assert limit(exp(x)*gamma(-third), x, oo) == -oo and limit(exp(x)/gamma(-third), x, oo) == -oo
    assert limit(exp(x)*gamma(-4*third), x, oo) == oo and limit(exp(x)*gamma(third), x, oo) == oo
    assert limit(exp(-x)*gamma(-third), x, oo) == 0
    assert limit(exp(x)*gamma(Symbol('p', positive=True)), x, oo) == oo


def test_kummer_function_with_a_moving_lower_parameter_and_an_argument_tending_to_minus_infinity() -> None:
    # the bug: limit(hyper((sqrt(2),), (x,), -x), x, oo) and limit(hyper((1/3,), (x,), -x), x, oo) stayed
    # unevaluated (the equivalents of Laplace's method were given for an argument tending to +oo only):
    # the end t = 0 of Euler's integral leads, (b/(b - w))**a. The same with irrational and negative
    # non-integer upper parameters, and the cases of an argument tending to +oo which were found before
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import Rational, oo, pi
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions.special.gamma_functions import gamma
    from sympy_extras.functions.special.hyper import hyper
    x = Symbol('x')
    third = Rational(1, 3)
    cases: list[tuple[Expr, Expr, Expr, Expr, Expr]] = [
        (sqrt(2), x, -x, Integer(1), 2**(-sqrt(2))),
        (third, x, -x, Integer(1), 2**(-third)),
        (-third, x, -x, Integer(1), 2**third),
        (Rational(-3, 2), x, -2*x, Integer(1), 3*sqrt(3)),
        (-sqrt(2), 2*x, -3*x, Integer(1), Rational(5, 2)**sqrt(2)),
        (pi, x + 5, -x/3, Integer(1), Rational(3, 4)**pi),
        (third, x**2, -x, Integer(1), Integer(1)),
        (sqrt(2), x, -x**2, x**sqrt(2), Integer(1)),
        # (an argument tending to +oo: found before, kept)
        (sqrt(2), x, x/2, Integer(1), 2**sqrt(2)),
        (third, x, x/2, Integer(1), 2**third),
    ]

    def number(e: Expr, at: int) -> mpmath.mpf:
        value = numeric_value(as_expr(e.subs(x, Integer(at))), 120)
        assert value is not None
        return value.real

    with mpmath.workdps(30):
        for a, b, w, factor, expected in cases:
            found = limit(hyper((a,), (b,), w)*factor, x, oo)
            assert (found - expected).simplify() == 0 or abs(number(found - expected, 1)) < mpmath.mpf(10)**-28, (a, w)
            errors = [abs(mpmath.hyp1f1(number(a, 1), number(b, at), number(w, at), maxterms=10**7)*number(factor, at)
                          - number(expected, 1)) for at in (100, 1600)]
            assert errors[1] < errors[0]/3 and errors[1] < 2e-2, (a, w, errors)
    assert limit(hyper((sqrt(2),), (x,), x), x, oo) == oo and limit(hyper((third,), (x,), x), x, oo) == oo
    assert limit(hyper((-sqrt(2),), (x,), x), x, oo) == 0
    # (these approach their limits like 1/sqrt(x): compared at 50 digits where they were added)
    assert limit(hyper((sqrt(2),), (x,), x)/x**(sqrt(2)/2), x, oo) == 2**(sqrt(2)/2 - 1)*gamma(sqrt(2)/2)/gamma(sqrt(2))
    assert limit(hyper((third,), (x,), x)/x**Rational(1, 6), x, oo) == 2**Rational(1, 6)*gamma(Rational(1, 6))/(2*gamma(third))


def test_expressions_which_are_complex_infinity_on_the_way() -> None:
    # limit(zoo*x, x, 0) and limit(zoo*log(x) + polylog(2, x), x, 1, '-') stayed unevaluated (SymPy 1.14
    # too): the expression, the value of gamma(1 - a)*f(x) at a pole of the parameter, is zoo at every
    # point of the approach
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions import exp, log, polylog, sin
    x = Symbol('x')
    assert limit(zoo*x, x, Integer(0), '+') == zoo
    assert limit(zoo + x, x, Integer(1)) == zoo
    assert limit(zoo*log(x), x, Integer(1), '-') == zoo
    assert limit(zoo*log(x)**2 + polylog(3, x), x, Integer(1), '-') == zoo
    assert limit(zoo*(x - 1) + 1/x, x, Integer(0), '+') == zoo
    assert limit(1 + zoo*exp(-x), x, oo) == zoo
    # a factor which takes the value 0 on the way (zoo*0 is nan there), two infinite terms, a factor of
    # unknown value: not decided
    assert isinstance(limit(zoo*sin(1/x), x, Integer(0), '+'), Limit)
    assert isinstance(limit(zoo*x + zoo, x, Integer(0), '+'), Limit)
    assert isinstance(limit(zoo*x*Symbol('a'), x, Integer(0), '+'), Limit)


def test_wrong_leading_terms_of_special_functions() -> None:
    # the old values, all of them SymPy 1.14's too, are in the comments
    from sympy_extras.core import E, EulerGamma, Integer, Rational, Symbol, oo, pi, sqrt
    from sympy_extras.core.limits import limit
    from sympy_extras.functions import (acosh, airybi, cosh, cot, coth, csch, elliptic_e, elliptic_k, erf, erfc, exp,
                                        expint, fibonacci, factorial, gamma, lambertw, sech, sinh, tanh, tan)
    from sympy_extras.core.numbers import I
    x = Symbol('x')
    one = Integer(1)
    for d in '+-':
        assert limit(coth(x) - 1/x, x, 0, d) == 0  # -oo: coth(x) was O(1) to the order 0
        assert limit(csch(x) - 1/x, x, 0, d) == 0
        assert limit((coth(x) - 1/x)/x, x, 0, d) == Rational(1, 3)
        assert limit(gamma(x) - coth(x), x, 0, d) == -EulerGamma
        assert limit(factorial(x - 2) + 1/x, x, 0, d) == EulerGamma - 1  # oo
        # 0: the coefficient sech(1) - 1/cosh(1) of the leading term is 0
        found = limit((sech(x + 1) - 1/cosh(one))/x, x, 0, d)
        assert (found + tanh(one)/cosh(one)).simplify() == 0
        assert limit((cot(x + I) + I*coth(one))/x, x, 0, d) == sinh(one)**-2
    # 1 and oo: the series of LambertW(x - exp(-1)) was that at 0
    assert limit(lambertw(x - exp(-1)) + 1, x, 0) == 0
    assert limit((lambertw(x - exp(-1)) + 1)/sqrt(x), x, 0) == sqrt(2)*sqrt(E)
    assert limit((lambertw(x + E) - 1)/x, x, 0) == exp(-1)/2
    # zoo
    assert limit(elliptic_e(sqrt(x)), x, 0) == pi/2
    assert limit((elliptic_e(sqrt(x)) - pi/2)/sqrt(x), x, 0) == -pi/8
    assert limit(elliptic_k(sqrt(x)), x, 0) == pi/2
    # -oo: the expansion of erf at oo used at -oo
    assert limit((erf(1/x) + 1)/x, x, 0, '-') == 0
    assert limit((erfc(x) - 2)*x, x, -oo) == 0
    assert limit(erf(1/x)*x, x, 0, '-') == 0
    # -oo, airybi(-1/x) being infinite: it grows as exp(2/3*(-1/x)**(3/2)), faster than 1/x falls (the
    # limit was left unevaluated before airybi had its asymptotic series)
    assert limit(airybi(-1/x) + 1/x, x, 0, '-') == oo
    # oo*sign(0)
    a = -exp(-one)
    assert not limit((acosh(x + a) - acosh(a))/x, x, 0).has(oo)
    # oo*sign(0) and oo*(0): the zeros in other forms
    for e, c in ((expint(2, 1 - x), expint(2, one)), (fibonacci(x + I), limit(fibonacci(x + I), x, 0))):
        assert not limit((e - c)/x, x, 0).has(oo), e
    assert limit(tan(x)/x, x, 0) == 1


def test_bounds_of_hidden_zeros() -> None:
    from sympy_extras.core import Integer, Rational, sqrt
    from sympy_extras.core.limits import hidden_zero
    from sympy_extras.functions import cosh, exp, sech
    one = Integer(1)
    assert hidden_zero(sech(one) - 1/cosh(one))
    assert hidden_zero(3*(sech(one) - 1/cosh(one))**2*sqrt(2))
    assert not hidden_zero(exp(Integer(-1000)))
    assert not hidden_zero(sech(one) - 1/cosh(one) + Rational(1, 10**60))


def test_rounding_of_complex_arguments() -> None:
    # -1, 0, 1, 0 and 1 (SymPy 1.14 too): the direction of a real argument
    from sympy_extras.core import Integer, Rational, Symbol, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.core.numbers import I
    from sympy_extras.functions import asin, ceiling, exp, floor, frac
    x = Symbol('x')
    for e in (floor(sqrt(x)), ceiling(sqrt(x)), frac(sqrt(x)), frac(I*x), floor(x + I/2), ceiling(-x - I*x),
              frac(exp(I*x)), floor(Rational(5, 2) + x), floor(x)):
        for d, side in (('+', 1), ('-', -1)):
            found = numeric_value(limit(e, x, 0, d) - e.subs(x, Rational(side, 10**8)), 80)
            assert found is not None and abs(found) < 2e-4, (e, d)
    assert isinstance(limit(floor(asin(x + 1)), x, 0, '+'), Limit)  # 1, is 1 - I
    assert limit(floor(asin(x + 1)), x, 0, '-') == Integer(1)


def test_sides_of_roots_and_cuts() -> None:
    # against values next to the point; before (and in SymPy 1.14): oo for the first from the left, the series in
    # sqrt(x) having been taken at x > 0; 0 for the quotients of sign; 0 for li(-x), Ei(I - 1/x); I*pi for Ci(-I - 1/x)
    import mpmath
    from sympy_extras.core import Integer, Rational, Symbol, pi, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.limits import Limit, limit
    from sympy_extras.core.numbers import I, oo
    from sympy_extras.functions import Ci, Ei, catalan, elliptic_e, erfc, erfcinv, exp, gamma, li, sign, subfactorial
    x = Symbol('x')
    for e in ((exp(sqrt(-x)) - 1)/x, (erfc(sqrt(-x)) - 1)/x, (elliptic_e(sqrt(-x)) - pi/2)/x,
              (gamma(1 + sqrt(-x)) - 1)/x, sqrt(x)*sqrt(-x)/x, (sign(x + I) - I)/x, sign(x + I*x), li(x), li(-x),
              li(I*x), li(Rational(1, 2) + I*x), Ei(I*x - 1)):
        for d, side in (('+', 1), ('-', -1)):
            found = limit(e, x, 0, d)
            value = numeric_value(e.subs(x, Rational(side, 10**14)), 100)
            assert value is not None and not isinstance(found, Limit), (e, d)
            infinite = found.has(oo, -oo)
            expected = numeric_value(found.subs(oo, 1).subs(-oo, -1), 100)
            assert expected is not None, (e, d, found)
            if infinite:
                assert abs(value) > 1000, (e, d, found)
                value, expected = value/abs(value), expected/abs(expected)
            assert abs(value - expected) < mpmath.mpf(10)**-2, (e, d, found)
    assert limit(Ei(I - 1/x), x, 0) == I*pi and limit(Ei(-I - 1/x), x, 0) == -I*pi
    assert limit(Ci(I - 1/x), x, 0) == I*pi and limit(Ci(-I - 1/x), x, 0) == -I*pi
    # -oo
    assert limit(subfactorial(-1/x) + 1/x, x, 0, '-') != -oo
    # oo, is 0
    assert isinstance(limit(x*erfcinv(2*x**2), x, 0), Limit)
    # RecursionError; catalan(x - 2) is gamma(x - 3/2)*4**(x - 2)/(sqrt(pi)*gamma(x))
    assert limit(catalan(x - 2), x, 0) == 0
    assert limit((sign(x + I) - I)/x, x, 0) == Integer(1)


def test_difference_quotients_of_functions_kept_as_leading_terms() -> None:
    # 0: besseli(1/2, x + I), its own leading term, did not cancel besseli(1/2, I)
    from sympy_extras.core import Integer, Rational, Symbol, sqrt
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.limits import limit
    from sympy_extras.core.numbers import I
    from sympy_extras.functions import besseli, besselj
    x = Symbol('x')
    for g in (sqrt(-x - I)*besseli(Rational(1, 2), x + I), sqrt(-x - I)*besselj(1, x + I)/sqrt(x + I)):
        e = (g - g.subs(x, Integer(0)))/x
        found = numeric_value(limit(e, x, 0) - e.subs(x, Rational(1, 10**12)), 150)
        assert found is not None and abs(found) < 1e-10, g


def test_small_roots_are_not_taken_exactly() -> None:
    # the value of Abs(sin(n)/n)**(1/n) at a rational point looked for exact roots of huge numbers, without end
    from sympy_extras.core import Rational, Symbol
    from sympy_extras.functions import Abs, sin
    from sympy_extras.series.branchcuts import number_near
    n = Symbol('n', positive=True, integer=True)
    assert number_near(Abs(sin(n)/n)**(1/n), n, Rational(700259, 7)) is None
    assert number_near(Abs(sin(n)/n)**2, n, Rational(700259, 7)) is not None


def test_a_symbolic_power_hidden_in_the_leading_coefficient() -> None:
    # the bug: x**p is exp(p*x) in Gruntz's algorithm, a coefficient of the powers of w = exp(-x), and the
    # terms were ordered without it: (x + 1)**p - x**p + 5 was oo for every p > 0 (it is 5 for p < 1, 6 for
    # p = 1), gamma(x + p)/gamma(x) - x**p was 0 (it is oo for p > 1)
    import pytest
    from sympy_extras.core.gruntz import gruntz
    from sympy_extras.core.numbers import Rational, oo, pi
    from sympy_extras.functions import exp, gamma
    p, t = Symbol('p', positive=True), Symbol('t', positive=True)
    for e in ((t + 1)**p - t**p + 5, t**p*(exp(1/t) - 1) + 5, gamma(t + p)/gamma(t) - t**p + 5):
        with pytest.raises(NotImplementedError):
            gruntz(e, t, oo)
    for k, expected in ((Rational(1, 2), 5), (pi/4, 5), (5*pi/4, oo), (Rational(5, 2), oo)):
        assert gruntz((t + 1)**k - t**k + 5, t, oo) == expected


def test_functions_of_an_argument_which_jumps_at_the_point() -> None:
    # the bug: the leading terms of exp, sin, cos, tan, tanh, gamma, digamma and of the functions without a
    # rule (zeta, loggamma, besselj) took their argument at the point, not from the side of the limit: at 0
    # from the left exp(acot(x)) was exp(pi/2) (acot(x) tends to -pi/2), sin(acot(x)) was 1, gamma(acot(x))
    # gamma(pi/2), exp(floor(x) + 1/3) exp(1/3), zeta(floor(x) + 13/3) zeta(13/3), sin(ceiling(x) - 1/3) at 0
    # from the right -sin(1/3); gamma(atan(x)) at -oo was gamma(AccumBounds(-pi/2, pi/2)) and atan(cos(atan(x)))
    # at oo AccumBounds(0, pi/4), the bounds of the substitution (SymPy has the same)
    from sympy_extras.core import Rational, Symbol, oo
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import (acot, atan, besselj, ceiling, cos, digamma, exp, floor, gamma, loggamma,
                                        sin, tan, tanh, zeta)
    x = Symbol('x')
    third = Rational(1, 3)
    cases = [(exp(acot(x)), '-'), (exp(atan(1/x)), '-'), (exp(floor(x) + third), '-'), (exp(ceiling(x) - third), '-'),
             (sin(acot(x)), '-'), (sin(floor(x) + third), '-'), (sin(ceiling(x) - third), '+'),
             (sin(acot(x)/2 + 1), '-'), (cos(acot(x) + 1), '-'), (tan(acot(x)/2), '-'), (tanh(acot(x)), '-'),
             (tanh(floor(x) + third), '-'), (gamma(acot(x)), '-'), (digamma(acot(x)), '-'),
             (gamma(floor(x)/4 + Rational(1, 2)), '-'), (zeta(floor(x) + Rational(13, 3)), '-'),
             (loggamma(ceiling(x) - third), '+'), (besselj(1, floor(x) + third), '-'), (atan(acot(x)), '-')]
    for e, side in cases:
        found = limit(e, x, 0, side)
        near = e.subs(x, Rational(1 if side == '+' else -1, 10**30))
        difference = numeric_value(found - near, 400)
        assert difference is not None and abs(difference) < 1e-20, (e, side, found)
    for e in (gamma(atan(x)), atan(cos(atan(x))), x*sin(cos(atan(x)))):
        for point, near_point in ((-oo, -10**30), (oo, 10**30)):
            found = limit(e, x, point)
            difference = numeric_value(found - e.subs(x, Rational(near_point)), 400)
            assert difference is not None and abs(difference) < 1e-20, (e, point, found)


def test_arctangent_of_an_argument_with_an_infinite_value_and_a_parameter() -> None:
    # the bug: the limit of atan(1/(a*x)) at 0 for a real a was atan(zoo/a),
    # the arctangent taken at the value zoo/a of the argument (SymPy 1.14 has
    # the same); the leading term of an infinite argument with a factor of
    # unknown sign now goes through the logarithms, as that of zoo does:
    # pi/2*sign(a) from the right for a real a. atan(a/x) and atan(a*x) at oo
    # were left unevaluated
    import mpmath
    from sympy_extras.core import I, Rational, oo
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.functions import atan
    x = Symbol('x')
    for a in (Symbol('a', real=True), Symbol('a')):
        for e, point, side in ((atan(1/(a*x)), Integer(0), '+'), (atan(1/(a*x)), Integer(0), '-'),
                               (atan(a/x), Integer(0), '+'), (atan(a*x), oo, '-')):
            found = limit(e, x, point, side)
            assert not isinstance(found, Limit) and not found.has(zoo), (e, side, found)
            for v in (Integer(2), Rational(-1, 3), 1 + I, -3*I):
                if a.is_real and v.is_real is not True:
                    continue
                value = numeric_value(as_expr(found._xreplace_evaluated({a: v})), 100)
                with mpmath.workdps(60):
                    t = mpmath.mpf(10)**30 if point == oo else mpmath.mpf(10)**-30 * (1 if side == '+' else -1)
                    w = numeric_value(v, 200)
                    expected = mpmath.atan(1/(w*t)) if e.args[0] == 1/(a*x) else \
                        mpmath.atan(w/t) if e.args[0] == a/x else mpmath.atan(w*t)
                    assert value is not None and abs(value - expected) < 1e-20, (e, side, v, found)


def test_limit_of_a_power_with_an_unexpanded_base() -> None:
    # the bugs: the leading term of exp(z*log(catalan(1/z))) took the argument at 0 by substitution,
    # 0*log(catalan(zoo)), which is 0; and the heuristics evaluated lucas(1/z)**z at 0 as oo**0 = 1. The
    # limits of fibonacci(n)**(1/n), catalan(n)**(1/n) and lucas(n)**(1/n) at oo were 1 (SymPy has the same)
    from sympy_extras.core.numbers import GoldenRatio, oo
    from sympy_extras.functions import catalan, fibonacci, lucas
    n = Symbol('n')
    assert limit(fibonacci(n)**(1/n), n, oo) == GoldenRatio
    for e, value in ((catalan(n)**(1/n), Integer(4)), (lucas(n)**(1/n), GoldenRatio), (lucas(n)**(2/n), GoldenRatio**2)):
        found = limit(e, n, oo)
        assert isinstance(found, Limit) or found == value, (e, found)
    assert limit(n**(1/n), n, oo) == 1


def test_gruntz_of_order_terms() -> None:
    # sympy/sympy#2865: gruntz dropped every Order term, so gruntz(O(1/x, (x, oo)), x, 0) and
    # gruntz(O(x, (x, oo)), x, 0) were 0 (an Order at oo says nothing near 0), and so was gruntz(O(1, x), x, 0)
    # (O(1) is any bounded function); now they raise, and limit stays unevaluated
    from sympy.testing.pytest import raises
    from sympy_extras.core.gruntz import gruntz
    from sympy_extras.core.numbers import oo
    from sympy_extras.core.order import order
    x = Symbol('x')
    for e in (order(1/x, (x, oo)), order(x, (x, oo)), order(Integer(1), x), 1 + order(1/x, (x, oo))):
        raises(NotImplementedError, lambda: gruntz(e, x, Integer(0)))
        if e != order(Integer(1), x):  # limit keeps SymPy's rule: the limit of O(1, x) is O(1, x)
            assert isinstance(limit(e, x, 0), Limit), e
    # an Order at the point which vanishes there is still dropped
    assert gruntz(x + order(x**2, x), x, Integer(0)) == 0
    assert gruntz(1 + order(1/x, (x, oo)), x, oo) == 1


def test_airy_functions_grow_exponentially() -> None:
    # sympy/sympy#10804: Gruntz's algorithm took airybi(x) for a function of the comparability class of x, so that
    # the limit of airybi(x)*x**(1/4)*exp(-2*x**(3/2)/3) at oo was 0 (1/limit**2 zoo, not pi), and that of
    # airyai(x)*x**(1/4)*exp(2*x**(3/2)/3) raised; now they go through the helpers _airyais, _airybis
    # (DLMF 9.7.5, 9.7.7), and the values are checked against mpmath
    import mpmath
    from sympy_extras.core.evalf import numeric_value
    from sympy_extras.core.numbers import Rational, oo, pi
    from sympy_extras.core.power import sqrt
    from sympy_extras.functions import airyai, airybi, exp
    from sympy_extras.functions.elementary.miscellaneous import root
    x = Symbol('x')
    zeta = Rational(2, 3)*x**Rational(3, 2)
    found = limit(airybi(x)*root(x, 4)*exp(-zeta), x, oo)
    assert 1/found**2 == pi
    assert limit(airyai(x)*x**Rational(1, 4)*exp(zeta), x, oo) == 1/(2*sqrt(pi))
    product = limit(sqrt(x)*airyai(x)*airybi(x), x, oo)
    assert product == 1/(2*pi)
    value = numeric_value(product, 100)
    with mpmath.workdps(30):
        t = mpmath.mpf(10)**8
        assert value is not None and abs(value - mpmath.sqrt(t)*mpmath.airyai(t)*mpmath.airybi(t)) < 1e-10
    assert limit(airybi(x)*exp(-zeta), x, oo) == 0
    assert limit(airyai(x)/airyai(x + 1), x, oo) == oo
    assert limit(exp(-x**3)*airybi(x**2), x, oo) == 0


def test_fast_growing_combinatorial_functions() -> None:
    # sympy/sympy#6909: Gruntz's algorithm took bernoulli(2*k) for a function of the comparability class of k:
    # the limit of (-1)**(k + 1)*bernoulli(2*k)*(2*pi)**(2*k)/(2*factorial(2*k)) at oo was 0 (it is 1 for an
    # integer k, and has none over the reals); so were those of bell(k)*exp(-k) (oo) and
    # subfactorial(k)/factorial(k) (exp(-1)); now they stay unevaluated
    from sympy_extras.core.numbers import oo, pi
    from sympy_extras.functions import exp, factorial
    from sympy_extras.functions.combinatorial.factorials import subfactorial
    from sympy_extras.functions.combinatorial.numbers import bell, bernoulli, euler, lucas
    k = Symbol('k')
    for e in ((-1)**(k + 1)*bernoulli(2*k)*(2*pi)**(2*k)/(2*factorial(2*k)), bell(k)*exp(-k),
              subfactorial(k)/factorial(k), euler(2*k)/factorial(2*k), lucas(k)/factorial(k)):
        assert isinstance(limit(e, k, oo), Limit), e


def test_limits_of_min_and_max() -> None:
    # sympy/sympy#30586: Gruntz's algorithm has no mrv set for Min and Max, functions of several arguments:
    # limit(Min(x, x**2, x**3), x, 0) raised NotImplementedError, as in SymPy. They are written with Abs,
    # (a + b - Abs(a - b))/2 for real arguments, and the nested Abs has its leading term
    from sympy_extras.core.numbers import oo
    from sympy_extras.functions import Abs, Max, Min, sin
    x = Symbol('x', real=True)
    y = Symbol('y')
    assert limit(Min(x, x**2, x**3), x, 0) == 0
    assert limit(Min(x, x**2, x**3), x, 0, '-') == 0
    assert limit(Min(x, x**2, x**3), x, oo) == oo
    assert limit(Min(x, x**2, x**3), x, -oo) == -oo
    assert limit(Max(x, x**2, x**3), x, -oo) == oo
    assert limit(Max(sin(x)/x, 2), x, 0) == 2
    assert limit(x*Max(1/x, 3), x, 0) == 1
    # Min(y, y**2) is y**2 on the right of 0 and y on the left
    assert limit(Min(y, y**2)/y, y, 0) == 0
    assert limit(Min(y, y**2)/y, y, 0, '-') == 1
    assert Abs(x**2 - Abs(x)).as_leading_term(x) == x
