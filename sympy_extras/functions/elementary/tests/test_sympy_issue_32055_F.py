"""sympy/sympy#32055, group F: the leading terms and series of the
elementary functions that the limits of the items need (values checked
with mpmath, see ``core/tests/test_sympy_issue_32055_F.py``)."""
from __future__ import annotations

from sympy_extras.core import Integer, Rational, Symbol
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import ceiling, exp, floor, frac, log, sign
from sympy_extras.functions.elementary._series import moving_side

h = Symbol('h')
a = Symbol('a')
t = Symbol('t', positive=True)


def test_lf7_rounding_leading_terms_at_a_symbolic_point() -> None:
    # sympy/sympy#32055 LF7: floor(h + a) at h = 0 was a
    assert floor(h + a).as_leading_term(h, cdir=Integer(1)) == floor(a)
    assert floor(h + a).as_leading_term(h, cdir=Integer(-1)) == ceiling(a) - 1
    assert ceiling(h + a).as_leading_term(h, cdir=Integer(1)) == floor(a) + 1
    assert frac(h + a).as_leading_term(h, cdir=Integer(-1)) == a - ceiling(a) + 1


def test_lf10_sign_leading_term_of_a_vanishing_argument() -> None:
    # sympy/sympy#32055 LF10: floor(h + 1/2) is 0 next to h = 0, its sign was 1
    assert sign(floor(h + Rational(1, 2))).as_leading_term(h, cdir=Integer(1)) == 0
    assert sign(floor(h)).as_leading_term(h, cdir=Integer(-1)) == -1


def test_lg21_moving_side_of_flat_functions() -> None:
    # sympy/sympy#32055 LG21: exp(-1/t) has no nonzero derivative at 0 (the search did not end)
    assert moving_side(exp(-1/t), t) == 1
    assert moving_side(-exp(-1/t), t) == -1
    assert moving_side(floor(t + Rational(1, 2)), t) == 0


def test_lg4_exp_of_a_multiple_of_log() -> None:
    # sympy/sympy#32055 LG4: exp((-h - 1)*log(h)) is h**(-h - 1) = 1/h - log(h) + ...; its series was itself
    # and its leading term with a logx exp(-logx), taken for a constant
    found = exp((-h - 1)*log(h)).nseries(h, n=1)
    assert found.removeO() == 1/h
    logx = Dummy('logx')
    assert exp((-h - 1)*log(h)).as_leading_term(h, logx=logx) == 1/h
