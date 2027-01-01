"""Wrong answers of the native assumptions found by the noon round's
cross-checks of task AX2, fixed in ``analysis.py`` and ``facts.py``
(files of task AX1): checked against the relations at sample points."""
from __future__ import annotations

from sympy_extras.core import Ne, Rational, Symbol, oo
from sympy_extras.core.logic import Boolean
from sympy_extras.core.relational import Gt, Lt, Relational
from sympy_extras.assumptions.analysis import decide_relational
from sympy_extras.assumptions.ask import ask
from sympy_extras.assumptions.facts import Facts, normalize

x, y, a = Symbol('x'), Symbol('y'), Symbol('a')


def _relation(b: Boolean) -> Relational:
    assert isinstance(b, Relational)
    return b


def test_monotone_in_a_variable_whose_domain_has_a_gap() -> None:
    # x**3 - 12*x + y > 0 was True for -3 < x < 13/5, x**2 > 25/4, 0 < y < 1/10: the derivative 3*x**2 - 12 is
    # positive on the two pieces of the domain of x, not on their hull, where the monotone function was read
    # at its corners (9 at x = -3); it is -14 at x = 2.55
    facts = Facts([x > -3, x < Rational(13, 5), x**2 > Rational(25, 4), y > 0, y < Rational(1, 10)])
    assert decide_relational(_relation(x**3 - 12*x + y > 0), facts) is None
    assert ask(x**3 - 12*x + y > 0, [x > -3, x < Rational(13, 5), x**2 > Rational(25, 4), y > 0,
                                     y < Rational(1, 10)]) is not True
    at = {x: Rational(51, 20), y: Rational(1, 20)}
    value = (x**3 - 12*x + y).subs(at)
    assert isinstance(value, Rational) and value < 0
    # 1/x + y > 0 and 1/x + y < 2 were both True for -1 < x < 1, x != 0, 0 < y < 1: 1/x has a pole at 0
    facts = Facts([x > -1, x < 1, Ne(x, 0), y > 0, y < 1])
    assert decide_relational(_relation(1/x + y > 0), facts) is None
    assert decide_relational(_relation(1/x + y < 2), facts) is None
    # on a domain without a gap the corners still decide
    assert decide_relational(_relation(1/x + y > 0), Facts([x > 0, x < 1, y > 0, y < 1])) is True
    assert decide_relational(_relation(x**3 - 12*x + y > 0), Facts([x > Rational(5, 2), x < Rational(13, 5), y > 0,
                                                         y < Rational(1, 10)])) is False


def test_bound_at_infinity_with_a_denominator() -> None:
    # 1/a < oo was normalized into a*(1 - oo*a) < 0 (its denominator cleared), and ask answered False under a > 0
    assert ask(Lt(1/a, oo), [a > 0]) is True
    assert ask(Lt(-oo, 1/a), [a > 0]) is True
    assert ask(Gt(1/(a - 1), -oo), [a > 2]) is True
    assert not normalize(Lt(1/a, oo)).has(oo)
