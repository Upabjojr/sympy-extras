"""sympy/sympy#32055, group F: limits at infinity (Gruntz's algorithm) and
at finite points.

Every value was checked with mpmath along the approach direction at several
scales (``x = exp(y)`` up to ``y = 1e30`` for the functions of ``log(x)``),
never with our own ``limit``."""
from __future__ import annotations

from sympy_extras.core import I, Integer, Rational, Symbol, mod, oo, pi, sqrt, zoo
from sympy_extras.core.accumbounds import AccumBounds
from sympy_extras.core.expr import Expr
from sympy_extras.core.gruntz import gruntz
from sympy_extras.core.limits import Limit, limit
from sympy_extras.core.numbers import EulerGamma, NaN
from sympy_extras.core.order import order
from sympy_extras.functions import (Ei, besselj, ceiling, cos, digamma, exp, floor, frac, harmonic, li, log, loggamma,
                                   polygamma, sign, sin, tanh)

x = Symbol('x')
w = Symbol('w')
a = Symbol('a')
p = Symbol('p', positive=True)
m = Symbol('m', integer=True, positive=True)
r = Symbol('r', real=True)
k = Symbol('k', integer=True)


def test_lg1_functions_of_log_at_infinity() -> None:
    # sympy/sympy#32055 LG1: the leading terms of li, Ei, _eis and the gamma family of log(1/w) are taken on
    # the log scale (a coefficient in logx, of x**0, or x**k*exp(-k*logx)*Ei(...) for Ei), not kept in log(1/w)
    assert limit(li(x)*log(x)/x - 1, x, oo) == 0
    assert limit(li(x) - x/log(x), x, oo) is oo
    assert limit(sign(li(x) - x/log(x)), x, oo) == 1
    assert limit((li(x)*log(x)/x - 1)*log(x), x, oo) == 1
    assert limit((Ei(log(x))*log(x)/x - 1)*log(x), x, oo) == 1
    assert limit(digamma(log(x)) - log(log(x)), x, oo) == 0
    assert limit(harmonic(log(x)) - log(log(x)), x, oo) == EulerGamma
    assert limit(polygamma(1, log(x))*log(x) - 1, x, oo) == 0
    assert limit(loggamma(log(x)) - log(x)*log(log(x)) + log(x), x, oo) == -oo
    # (the first ones of each pair, right before)
    assert limit(digamma(x) - log(x), x, oo) == 0
    assert limit(harmonic(x) - log(x), x, oo) == EulerGamma
    assert limit(loggamma(x) - x*log(x) + x, x, oo) == -oo


def test_lg1_gruntz_alone() -> None:
    # sympy/sympy#32055 LG1
    assert gruntz(digamma(log(p)) - log(log(p)), p, oo) == 0
    assert gruntz(li(p)*log(p)/p - 1, p, oo) == 0


def test_lg4_powers_with_log_exponents() -> None:
    # sympy/sympy#32055 LG4: x**(1 + 1/x) - x - log(x) is log(x)**2/(2*x) + ...
    assert limit(x**(1 + 1/x) - x - log(x), x, oo) == 0
    assert limit(x**(1 - 1/x) - x + log(x), x, oo) == 0
    assert limit(x**(1 + 1/x**2) - x, x, oo) == 0
    assert limit(w**(w - 1) - 1/w - log(w), w, 0, '+') == 0
    assert limit(x**(1 + 1/x) - x - log(x) - log(x)**2/(2*x), x, oo) == 0
    assert limit((x**(1 + 1/x) - x - log(x))*x/log(x)**2, x, oo) == Rational(1, 2)
    assert limit(x**(2 + 1/x) - x**2 - x*log(x), x, oo) is oo
    assert gruntz(p**(1 + 1/p) - p - log(p), p, oo) == 0


def test_lg6_rounding_of_an_integer_variable() -> None:
    # sympy/sympy#32055 LG6: no NotImplementedError, and no loose bounds (Mod(m, 2) is 0 or 1, not AccumBounds(0, 2))
    assert isinstance(limit(2*floor(m/2) - m, m, oo), Limit)
    assert isinstance(limit(ceiling(m/2) - m/2, m, oo), Limit)
    assert limit(mod(m, 2)/m, m, oo) == 0
    # (a real variable: the bounds are those of the values)
    assert limit(2*floor(x/2) - x, x, oo) == AccumBounds(-2, 0)


def test_lg8_imaginary_coefficient_in_the_variable() -> None:
    # sympy/sympy#32055 LG8: the sign of the real factor next to oo, not c0*oo with c0 in Gruntz's Dummy
    assert limit(I*exp(x)*(1 - x), x, oo) == -oo*I
    assert limit(I*exp(x)*(log(x) - x), x, oo) == -oo*I
    assert limit(exp(x)*(1 - x), x, oo) == -oo


def test_lg10_no_leading_term_is_unevaluated() -> None:
    # sympy/sympy#32055 LG10: Gruntz's "no leading term" leaves the limit unevaluated (it raised)
    assert isinstance(limit(besselj(0, x - floor(x)), x, oo), Limit)
    assert isinstance(limit(besselj(0, frac(x)), x, oo), Limit)


def test_lg19_complex_order() -> None:
    # sympy/sympy#32055 LG19: the order 2/3 - I raised TypeError
    found = limit((x + 1)**(Rational(1, 3) + I) - x**(Rational(1, 3) + I), x, oo)
    assert isinstance(found, Limit) or found == 0
    assert limit(((x + 1)**(Rational(1, 3) + I) - x**(Rational(1, 3) + I))*x**(Rational(2, 3) - I), x, oo) \
        == Rational(1, 3) + I


def test_lg21_rounding_of_a_flat_argument() -> None:
    # sympy/sympy#32055 LG21: these did not return
    assert limit(floor(exp(-x)), x, oo) == 0
    assert limit(ceiling(2 + exp(-x)), x, oo) == 3
    assert limit(floor(1 + exp(-1/x)), x, 0) == 1
    assert limit(floor(exp(-sqrt(x))), x, oo) == 0
    assert limit(floor(x**(-x)), x, oo) == 0
    assert limit(floor(2 - exp(-x)), x, oo) == 1
    assert limit(ceiling(exp(-x)), x, oo) == 1
    assert limit(floor(exp(x)), x, -oo) == 0
    assert limit(floor(exp(-1/x)), x, 0, '+') == 0
    assert limit(floor(tanh(x)), x, oo) == 0


def test_lg21_dir_gives_up_on_flat_functions() -> None:
    # sympy/sympy#32055 LG21: the derivatives of exp(-1/x) at 0 all vanish
    assert isinstance((exp(-1/x)).dir(x, Integer(1), 3), NaN)


def test_lf3_one_sided_values_inside_functions() -> None:
    # sympy/sympy#32055 LF3
    assert limit(log(ceiling(x)), x, 1, '-') == 0
    assert limit(exp(mod(x, 2)), x, 2, '-') == exp(2)
    assert limit(mod(x, 2), x, 2, '-') == 2
    assert limit(mod(x, 2), x, 2, '+') == 0
    assert limit(log(floor(x)), x, 2, '-') == 0


def test_lf3_mod_leading_term_and_series() -> None:
    # sympy/sympy#32055 LF3: Mod(h + 2, 2) next to h = 0 from the left is h + 2
    h = Symbol('h')
    assert mod(h + 2, 2).as_leading_term(h, cdir=Integer(-1)) == 2
    assert mod(h, 2).nseries(h, n=3) == h + order(h**3, h)


def test_lf7_rounding_at_a_symbolic_point() -> None:
    # sympy/sympy#32055 LF7: floor(x) at a was a
    assert limit(floor(x), x, a) == floor(a)
    assert limit(floor(x), x, a, '-') == ceiling(a) - 1
    assert limit(ceiling(x), x, a) == floor(a) + 1
    assert limit(ceiling(x), x, a, '-') == ceiling(a)
    assert limit(frac(x), x, a) == a - floor(a)
    assert limit(frac(x), x, a, '-') == a - ceiling(a) + 1
    assert limit(floor(x + pi*a), x, 0) == floor(pi*a)
    assert limit(floor(x), x, k, '-') == k - 1
    assert limit(ceiling(x), x, k) == k + 1
    assert limit(floor(x), x, Rational(3, 2)) == 1


def test_lf10_sign_of_an_argument_zero_near_the_point() -> None:
    # sympy/sympy#32055 LF10: these were 1
    assert limit(sign(floor(x)), x, 0) == 0
    assert limit(sign(floor(x)), x, Rational(1, 2)) == 0
    assert limit(sign(x - floor(x) - frac(x)), x, 1, '-') == 0
    assert limit(sign(floor(x)), x, 0, '-') == -1
    assert limit(sign(x), x, 0) == 1


def test_lf15_floor_of_a_square_root_on_the_cut() -> None:
    # sympy/sympy#32055 LF15: this did not return
    assert limit(floor(sqrt(x)), x, -1, '+') == 0


def test_lf17_floor_with_no_derivative_sign() -> None:
    # sympy/sympy#32055 LF17: these raised NotImplementedError
    assert limit(floor(x**x), x, 0) == 0
    assert limit(floor(1 + 1/log(x)), x, 0) == 0
    assert limit(floor(cos(x)**2 + sin(x)**2), x, 0, '-') == 1
    assert limit(floor(1 - x*(2 + sin(1/x))), x, 0) == 0
    assert limit(floor(1/log(x)), x, oo) == 0
    assert limit(ceiling(1/log(x)), x, oo) == 1


def test_lf20_zero_to_a_power() -> None:
    # sympy/sympy#32055 LF20: these were nan
    zero_to: Expr = Integer(0)**x
    assert limit(zero_to, x, 0) == 0
    assert limit(zero_to, x, 1) == 0
    assert limit(zero_to, x, -1) is zoo
    assert limit(zero_to, x, 0, '-') is zoo
    assert limit(Integer(0)**(x**2), x, 0) == 0
