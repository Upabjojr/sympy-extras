"""Integration round 30, merge: the square-root path of ``trager.py`` with
parameters falls back to the logarithmic part over the field of the
residues on the general curve (task TP), so ``trager_antiderivative`` and
``is_nonelementary_algebraic`` decide what ``curve_antiderivative`` does."""
from typing import Optional

from sympy_extras.core import I, Rational, Symbol
from sympy_extras.core.expr import Expr
from sympy_extras.core.function import diff
from sympy_extras.functions import sqrt
from sympy_extras._numeric import reliable_complex
from sympy_extras.integrals.trager import is_nonelementary_algebraic, trager_antiderivative

x = Symbol('x')
a = Symbol('a')
POINTS = [(Rational(3, 2), Rational(7, 10)), (Rational(-2), Rational(-13, 5)), (Rational(1, 2) + I, Rational(1, 3) + 2*I)]


def _checked(f: Expr, F: Optional[Expr]) -> None:
    assert F is not None
    for av, v in POINTS:
        value = reliable_complex(diff(F, x) - f, 20, {x: v, a: av})
        assert value is not None and abs(value) < 1e-15


def test_square_root_with_a_parameter_uses_the_curve() -> None:
    # None on 6f677ebd (the square-root path never tried the curve)
    for f in (1/((x - a)*sqrt(x**2 + 1)), x/((x**2 - a)*sqrt(x**4 + 1))):
        _checked(f, trager_antiderivative(f, x))


def test_verdict_with_a_parameter_uses_the_curve() -> None:
    # None on 6f677ebd; the divisor of the residues is not torsion at a
    # good specialisation of a (curves_parametric_logs)
    assert is_nonelementary_algebraic(1/((x - 1)*sqrt(x**3 + a)), x) is True
