"""Known bugs, batch 38: Float coefficients in series and limits (found by
the series round, task SC)."""
from sympy_extras.core import Float, Integer, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.limits import limit
from sympy_extras.functions import log, sin

x = Symbol('x')


def test_log_series_with_float_coefficients_keeps_its_terms() -> None:
    # the residue -2.2e-16 of the Float coefficients was taken for the leading
    # term of the argument: -0.036 + O(x**3), the terms in x and x**2 lost
    # (SymPy 1.14 has the bug too, Upabjojr/sympy-extras#25)
    found = log((x + Float('0.491'))/(Float('0.509') - x)).series(x, 0, 3).removeO()
    exact = log((x + Rational(491, 1000))/(Rational(509, 1000) - x)).series(x, 0, 3).removeO()
    for k in (0, 1, 2):
        ours = numeric_value(found.coeff(x, k), 60)
        reference = numeric_value(exact.coeff(x, k), 60)
        assert ours is not None and reference is not None
        assert abs(complex(ours) - complex(reference)) < 1e-12, k


def test_limit_at_a_float_point_of_an_expression_with_floats() -> None:
    # the expression's 0.1 was made 1/10 and the point left at the binary
    # value of 0.1: the limit of x - 0.1 at 0.1 was 5.55e-18
    assert limit(x - Float('0.1'), x, Float('0.1')) == 0
    found = limit((x - Float('0.1'))/sin(x - Float('0.1')), x, Float('0.1'))
    assert isinstance(found, Float) and found == Float('1.0')
    assert limit(1/(x - Float('0.1')), x, Float('0.1')) == limit(1/x, x, Integer(0))
