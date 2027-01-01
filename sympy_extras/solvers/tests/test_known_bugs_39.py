"""Known bugs, batch 39 (group B): coefficients which are zero without
being written 0 in ``solveset``."""
from sympy_extras.core import I, Integer, Rational, Symbol
from sympy_extras.core.evalf import numeric_value
from sympy_extras.core.expr import Expr
from sympy_extras.functions import cos, sin
from sympy_extras.sets.fancysets import Complexes
from sympy_extras.sets.sets import EmptySet, FiniteSet, Reals
from sympy_extras.solvers.solveset import solveset

x, a = Symbol('x'), Symbol('a')
hidden = sin(a)**2 + cos(a)**2 - 1


def test_hidden_zero_coefficients_in_solveset() -> None:
    # the coefficient (1 + I)**2 - 2*I of x is 0: the equation is -1 = 0, with
    # no solution; the zero test was made of the numerator with the term in x,
    # and the answer was ConditionSet(x, Eq(x*(-2*I + (1 + I)**2) - 1, 0), Complexes)
    assert solveset(((1 + I)**2 - 2*I)*x - 1, x, Complexes) is EmptySet
    assert solveset((sin(1)**2 + cos(1)**2 - 1)*x - 1, x, Complexes) is EmptySet
    assert solveset(((1 + I)**2 - 2*I)*x, x, Complexes) == Complexes
    # over the reals the quadratic term of hidden*x**2 + x - 1 vanishes: the
    # equation is x - 1 = 0; its roots were asked of the numerator with the term,
    # and the answer was a ConditionSet
    for domain in (Reals, Complexes):
        found = solveset(hidden*x**2 + x - 1, x, domain)
        assert isinstance(found, FiniteSet) and list(found.args) == [Integer(1)]
    # (the solution, checked at real points of both signs and complex ones)
    values: list[Expr] = [Rational(3, 2), Rational(-7, 3), 1 + 2*I, -Rational(1, 2) - I]
    for value in values:
        residual = numeric_value((hidden*x**2 + x - 1).subs({a: value, x: Integer(1)}), 120)
        assert residual is not None and abs(complex(residual)) < 1e-25
    # a hidden zero in the leading coefficient of the denominator: its only
    # pole is 2, and -2 is a solution for every a; the answer was
    # ConditionSet(x, Ne(x**2*hidden + x - 2, 0), {-2, 2})
    found = solveset((x**2 - 4)/(hidden*x**2 + x - 2), x, Complexes)
    assert isinstance(found, FiniteSet) and list(found.args) == [Integer(-2)]
