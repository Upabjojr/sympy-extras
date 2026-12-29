"""sympy/sympy#32055, group F, LG1: the leading terms of the special
functions of ``log(1/h)`` are taken on the log scale (values of the limits
checked with mpmath, see ``core/tests/test_sympy_issue_32055_F.py``)."""
from __future__ import annotations

from sympy_extras.core import Integer, Symbol
from sympy_extras.core.symbol import Dummy
from sympy_extras.functions import Ei, digamma, exp, harmonic, li, log, loggamma, polygamma
from sympy_extras.functions.special.error_functions import eis

h = Symbol('h')
logx = Dummy('logx')


def test_lg1_slowly_growing_functions_of_log() -> None:
    # sympy/sympy#32055 LG1: digamma(log(1/h)) kept log(1/h) and was compared as a term of the order of log(h)
    assert digamma(log(1/h)).as_leading_term(h, logx=logx) == polygamma(0, -logx)
    assert harmonic(log(1/h)).as_leading_term(h, logx=logx) == harmonic(-logx)
    assert loggamma(log(1/h)).as_leading_term(h, logx=logx) == loggamma(-logx)
    assert polygamma(1, log(1/h)).as_leading_term(h, logx=logx) == polygamma(1, -logx)
    assert eis(log(1/h)).as_leading_term(h, logx=logx) == eis(-logx)


def test_lg1_ei_and_li_on_the_log_scale() -> None:
    # sympy/sympy#32055 LG1: Ei(-logx) is no coefficient of h**0 (it grows like 1/h)
    expected = exp(logx)*Ei(-logx)/h
    assert Ei(log(1/h)).as_leading_term(h, logx=logx) == expected
    assert li(1/h).as_leading_term(h, logx=logx) == expected
    # (without a logx the function stays)
    assert li(1/h).as_leading_term(h) == li(1/h)
    assert li(1/h).as_leading_term(h, cdir=Integer(1)) == li(1/h)
