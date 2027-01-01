"""The defaults of ``definite_integral`` decided on 2027-01-01: a divergent
integral gets no value unless it diverges with one sign, the principal
value is taken only when asked for, and a value as an infinite series is
given only when asked for (``series=True``)."""
import mpmath

from sympy_extras.concrete.expr_with_limits import Sum
from sympy_extras.core import Integer, Symbol, oo
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import cos, exp
from sympy_extras.integrals.definite import definite_integral
from sympy_extras.integrals.divergence import integral_divergence
from sympy_extras.integrals.integral import Integral

x = Symbol('x')


def test_divergent_integrals_get_no_value_unless_of_one_sign() -> None:
    assert definite_integral(1/x**2, (x, -1, 1)) == oo
    assert definite_integral(1/x, (x, 0, 1)) == oo
    assert definite_integral(1/x, (x, -1, 1)) == Integral(1/x, x, Integer(-1), Integer(1))
    assert definite_integral(cos(x), (x, 0, oo)) == Integral(cos(x), x, Integer(0), oo)
    # the verdict is asked of integral_divergence
    assert integral_divergence(cos(x), (x, 0, oo)) is not None


def test_principal_value_only_when_asked_for() -> None:
    assert isinstance(definite_integral(1/x, (x, -1, 1)), Integral)
    assert definite_integral(1/x, (x, -1, 1), principal_value=True) == 0


def test_series_value_only_when_asked_for() -> None:
    # Bernoulli's sophomore's dream: the integral of x**x over (0, 1) has no
    # closed form; it stays unevaluated by default, the series on request
    assert definite_integral(x**x, (x, 0, 1)) == Integral(x**x, x, Integer(0), Integer(1))
    found = definite_integral(x**x, (x, 0, 1), series=True)
    assert found.has(Sum) and not found.has(Integral)
    value = numeric_value(found, 60)
    assert value is not None
    mpmath.mp.dps = 30
    want = mpmath.quad(lambda t: t**t, [0, 1])
    mpmath.mp.dps = 15
    assert abs(complex(value) - complex(want)) < 1e-25
    # an integral with a closed form is not changed by the option
    assert definite_integral(exp(-x), (x, 0, oo), series=True) == 1
