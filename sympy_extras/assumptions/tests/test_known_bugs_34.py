"""Regression tests of the known bugs, batch 34, in the assumptions: the
membership of a point (a tuple, an element of a set since batch 33) is an
atom of the facts, as the foreign membership which the interop made of it
was (``normalize`` raised ``TypeError: Contains takes an expression and a
set``)."""
from __future__ import annotations

from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.facts import Facts, normalize, to_predicates
from sympy_extras.core import Symbol, Tuple
from sympy_extras.sets import Contains, Reals, product_set

x = Symbol('x')


def test_membership_of_a_point_is_an_atom() -> None:
    # normalize(Contains((x, 1), Reals x Reals)) raised TypeError; it is kept as it is, as the membership of a
    # tuple which interop wrapped as a foreign Boolean was
    point = Contains(Tuple(x, 1), product_set(Reals, Reals))
    assert normalize(point) == point
    assert to_predicates(point) is None
    assert point in Facts(point & (x > 0)).conjuncts
    # the facts beside it still decide a query
    assert ask(x > 0, point & (x > 1)) is True
