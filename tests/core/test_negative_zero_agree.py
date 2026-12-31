"""The numerical values of powers of negative reciprocals: the Rust port took the
side of the logarithm below its cut, for the imaginary part ``-0`` of the
quotient (the conjugate of the value), and panicked on a power of ``exp(0)``."""
from __future__ import annotations

from typing import Final

import pytest

from sympy_extras.core import Expr, Pow, Rational, pi, sqrt
from sympy_extras.core.evalf import numeric_value
from sympy_extras.functions import Log, cos, exp, sin

from ..conftest import load

rc = load("sympy_extras_rs.core")
THIRD: Final[Rational] = Rational(1, 3)
VALUES: Final[list[Expr]] = [
    (1/(cos(1) - 1))**THIRD, (sin(1)/(cos(1) - 1))**THIRD, (1/(cos(1) - 1))**pi, (1/(1 - sqrt(2)))**sqrt(2),
    (cos(1) - 1)**THIRD, (sin(1)/(cos(1) - 1) - 1)**THIRD, exp(1/(cos(1) - 1))**THIRD,
    Log(Pow(cos(1) - 1, -1)), Pow(Pow(cos(1)/cos(1), sqrt(2)), pi), Pow(exp(sin(1)**2 + cos(1)**2 - 1), pi)]


@pytest.mark.parametrize('case', range(len(VALUES)))
@pytest.mark.parametrize('prec', [53, 120])
def test_powers_of_negative_reciprocals(case: int, prec: int) -> None:
    expected = numeric_value(VALUES[case], prec)
    found = rc.numeric_value(VALUES[case], prec)
    assert expected is not None and found is not None
    assert abs(complex(float(found[0]), float(found[1])) - complex(expected)) < 1e-13
