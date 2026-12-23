"""The findings of sympy/sympy#31296 on the multiplicity of rational
numbers."""
from __future__ import annotations

from fractions import Fraction

from sympy.testing.pytest import raises

from sympy_extras.core import Integer, Rational
from sympy_extras.simplify.powsimp import multiplicity


def _exponent(n: Fraction, p: int) -> int:
    """The exponent of the prime ``p`` in ``n``, by division."""
    count = 0
    while n.numerator % p == 0:
        n, count = n/p, count + 1
    while n.denominator % p == 0:
        n, count = n*p, count - 1
    return count


def test_multiplicity_of_the_inverse_of_an_integer() -> None:
    # F6: 0, the numerator of n was forgotten for p = 1/q
    seventh = Rational(1, 7)
    assert multiplicity(seventh, Integer(7)) == -1
    assert multiplicity(seventh, Integer(49)) == multiplicity(seventh, Rational(49, 5)) == -2
    assert multiplicity(seventh, Rational(1, 49)) == 2
    for q in (2, 3, 7):
        for a in range(1, 60):
            for b in range(1, 12):
                n, value = Rational(a, b), _exponent(Fraction(a, b), q)
                assert multiplicity(Integer(q), n) == value
                assert multiplicity(Rational(1, q), n) == -value


def test_multiplicity_ends() -> None:
    # these did not end
    assert multiplicity(Integer(1), Rational(1, 3)) == 0
    assert multiplicity(Rational(-1, 7), Rational(1, 49)) == 2
    raises(ValueError, lambda: multiplicity(Rational(2, 3), Integer(0)))
    # 0 was returned
    raises(ValueError, lambda: multiplicity(Rational(1, 7), Integer(0)))
